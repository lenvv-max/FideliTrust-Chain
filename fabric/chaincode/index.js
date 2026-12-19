'use strict';
// FideliTrust-Chain chaincode: same functions as contracts/FideliTrustChain.sol, adapted to Fabric.
//  - writes are restricted to the trust oracle's organisation (ORACLE_MSP, default Org1MSP)
//  - batch ids are chosen by the oracle (run/window), avoiding a global counter that would cause MVCC conflicts
//  - Merkle trees use sorted-pair SHA-256 (Fabric-native) instead of keccak256
const { Contract } = require('fabric-contract-api');
const crypto = require('crypto');

const ORACLE_MSP = process.env.ORACLE_MSP || 'Org1MSP';
const sha256 = (buf) => crypto.createHash('sha256').update(buf).digest();

function txTime(ctx) {
    const t = ctx.stub.getTxTimestamp();
    const s = t.seconds;
    return Number(typeof s === 'object' && s !== null ? s.toString() : s);
}

async function getJSON(ctx, key) {
    const b = await ctx.stub.getState(key);
    return b && b.length ? JSON.parse(b.toString()) : null;
}

function requireOracle(ctx) {
    const msp = ctx.clientIdentity.getMSPID();
    if (msp !== ORACLE_MSP) {
        throw new Error(`not oracle: ${msp}`);
    }
}

function intIn(v, lo, hi, name) {
    const x = Number(v);
    if (!Number.isInteger(x) || x < lo || x > hi) {
        throw new Error(`${name} out of range`);
    }
    return x;
}

class FideliTrustContract extends Contract {
    constructor() { super('FideliTrust'); }

    async RegisterService(ctx, id, metadataHash) {
        requireOracle(ctx);
        const key = ctx.stub.createCompositeKey('svc', [id]);
        if (await getJSON(ctx, key)) { throw new Error('exists'); }
        const s = { metadataHash, level: 2, trustBp: 8000, updatedAt: txTime(ctx) };
        await ctx.stub.putState(key, Buffer.from(JSON.stringify(s)));
        ctx.stub.setEvent('ServiceRegistered', Buffer.from(JSON.stringify({ id, metadataHash })));
    }

    async UpdateTrustState(ctx, id, level, trustBp, evidenceHash) {
        requireOracle(ctx);
        const key = ctx.stub.createCompositeKey('svc', [id]);
        const s = await getJSON(ctx, key);
        if (!s) { throw new Error('unknown'); }
        const lv = intIn(level, 0, 2, 'level'); const tb = intIn(trustBp, 0, 10000, 'trustBp');
        ctx.stub.setEvent('TrustTransition', Buffer.from(JSON.stringify({ id, from: s.level, to: lv, trustBp: tb, evidenceHash })));
        s.level = lv; s.trustBp = tb; s.updatedAt = txTime(ctx);
        await ctx.stub.putState(key, Buffer.from(JSON.stringify(s)));
    }

    async SetAssetGate(ctx, asset, open, pDBp, pFBp, evidenceHash) {
        requireOracle(ctx);
        const a = { open: open === true || open === 'true', pDBp: intIn(pDBp, 0, 10000, 'pDBp'),
            pFBp: intIn(pFBp, 0, 10000, 'pFBp'), updatedAt: txTime(ctx) };
        await ctx.stub.putState(ctx.stub.createCompositeKey('asset', [asset]), Buffer.from(JSON.stringify(a)));
        ctx.stub.setEvent('GateTransition', Buffer.from(JSON.stringify({ asset, ...a, evidenceHash })));
    }

    async AnchorBatch(ctx, batchId, rootHex, count) {
        requireOracle(ctx);
        const key = ctx.stub.createCompositeKey('batch', [batchId]);
        if (await getJSON(ctx, key)) { throw new Error('batch exists'); }
        if (!/^[0-9a-f]{64}$/.test(rootHex)) { throw new Error('bad root'); }
        await ctx.stub.putState(key, Buffer.from(JSON.stringify({ root: rootHex, count: intIn(count, 1, 1e9, 'count') })));
        ctx.stub.setEvent('BatchAnchored', Buffer.from(JSON.stringify({ batchId, root: rootHex, count: Number(count) })));
    }

    /** Audit an off-chain record: leafHex = sha256 of the record, proofJson = JSON array of sibling hashes (hex). */
    async VerifyRecord(ctx, batchId, leafHex, proofJson) {
        const b = await getJSON(ctx, ctx.stub.createCompositeKey('batch', [batchId]));
        if (!b) { return false; }
        let h = Buffer.from(leafHex, 'hex');
        for (const p of JSON.parse(proofJson)) {
            const q = Buffer.from(p, 'hex');
            h = Buffer.compare(h, q) < 0 ? sha256(Buffer.concat([h, q])) : sha256(Buffer.concat([q, h]));
        }
        return h.toString('hex') === b.root;
    }

    async CanExecute(ctx, id, asset) {
        const s = await getJSON(ctx, ctx.stub.createCompositeKey('svc', [id]));
        const a = await getJSON(ctx, ctx.stub.createCompositeKey('asset', [asset]));
        return Boolean(s && s.level === 2 && a && a.open);
    }
}

/** Baseline: store every evidence record on the ledger. */
class FullEvidenceLogContract extends Contract {
    constructor() { super('FullLog'); }

    async LogEvidence(ctx, id, t, sBp, hBp, pDBp, pFBp, status, value) {
        const key = ctx.stub.createCompositeKey('ev', [id, String(t)]);
        const rec = { t: Number(t), sBp: Number(sBp), hBp: Number(hBp), pDBp: Number(pDBp), pFBp: Number(pFBp),
            status: Number(status), value: String(value) };
        await ctx.stub.putState(key, Buffer.from(JSON.stringify(rec)));
        ctx.stub.setEvent('Evidence', Buffer.from(JSON.stringify({ id, ...rec })));
    }
}

module.exports.FideliTrustContract = FideliTrustContract;
module.exports.FullEvidenceLogContract = FullEvidenceLogContract;
module.exports.contracts = [FideliTrustContract, FullEvidenceLogContract];
