'use strict';
// Latency / throughput / ledger-growth benchmark of the FideliTrust-Chain chaincode on the Fabric test-network.
// Usage: node bench.js            (expects fabric-samples in $FABRIC_SAMPLES or ~/fabric-samples, chaincode "fidelitrust")
const grpc = require('@grpc/grpc-js');
const { connect, hash, signers } = require('@hyperledger/fabric-gateway');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execSync } = require('child_process');
const { performance } = require('perf_hooks');
const { leafOf, tree, proof } = require('./merkle');

const FS = process.env.FABRIC_SAMPLES || path.join(os.homedir(), 'fabric-samples');
const CHANNEL = process.env.CHANNEL || 'mychannel';
const CC = process.env.CC_NAME || 'fidelitrust';
const PEER = 'peer0.org1.example.com';
const ORG = path.join(FS, 'test-network', 'organizations', 'peerOrganizations', 'org1.example.com');
const OUT = path.join(__dirname, '..', '..', 'results', 'fabric_bench.json');
const QUICK = process.argv.includes('--quick');

const firstFile = (d) => path.join(d, fs.readdirSync(d)[0]);
const h = (s) => crypto.createHash('sha256').update(String(s)).digest('hex');
const txt = (u8) => Buffer.from(u8).toString('utf8');   // gateway results are Uint8Array
const AUDIT_ONLY = process.argv.includes('--audit-only');

function ledgerBytes() {
    try {
        return Number(execSync(`docker exec ${PEER} du -sb /var/hyperledger/production/ledgersData`, { stdio: ['ignore', 'pipe', 'ignore'] }).toString().split(/\s+/)[0]);
    } catch (e) { return null; }
}

function stats(lat) {
    const s = [...lat].sort((a, b) => a - b);
    const q = (p) => s.length ? s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))] : null;
    return { mean_ms: s.length ? s.reduce((a, b) => a + b, 0) / s.length : null, p50_ms: q(0.5), p95_ms: q(0.95), max_ms: q(1) };
}

async function pool(n, conc, task) {
    const lat = []; const errors = {}; let next = 0;
    const t0 = performance.now();
    async function worker() {
        for (;;) {
            const i = next++;
            if (i >= n) return;
            const a = performance.now();
            try { await task(i); lat.push(performance.now() - a); } catch (e) {
                const k = String(e.message || e).slice(0, 80); errors[k] = (errors[k] || 0) + 1;
            }
        }
    }
    await Promise.all(Array.from({ length: Math.min(conc, n) }, worker));
    const wall = (performance.now() - t0) / 1000;
    return { n, concurrency: conc, ok: lat.length, errors, wall_s: wall, tps: lat.length / wall, ...stats(lat) };
}

async function main() {
    const tls = fs.readFileSync(path.join(ORG, 'peers', PEER, 'tls', 'ca.crt'));
    const client = new grpc.Client('localhost:7051', grpc.credentials.createSsl(tls), { 'grpc.ssl_target_name_override': PEER });
    const cert = fs.readFileSync(firstFile(path.join(ORG, 'users', 'User1@org1.example.com', 'msp', 'signcerts')));
    const key = crypto.createPrivateKey(fs.readFileSync(firstFile(path.join(ORG, 'users', 'User1@org1.example.com', 'msp', 'keystore'))));
    const gw = connect({ client, identity: { mspId: 'Org1MSP', credentials: cert }, signer: signers.newPrivateKeySigner(key), hash: hash.sha256,
        evaluateOptions: () => ({ deadline: Date.now() + 10000 }), endorseOptions: () => ({ deadline: Date.now() + 30000 }),
        submitOptions: () => ({ deadline: Date.now() + 10000 }), commitStatusOptions: () => ({ deadline: Date.now() + 120000 }) });
    const net = gw.getNetwork(CHANNEL);
    const ft = net.getContract(CC, 'FideliTrust');
    const fl = net.getContract(CC, 'FullLog');
    const tag = Date.now().toString(36);

    // one realistic evidence window: 60 steps x (12 services + 1 asset record) = 780 leaves
    const recs = Array.from({ length: 780 }, (_, i) => ({ id: i % 13, t: Math.floor(i / 13), s: 9000 - (i % 7) * 100, h: 8500, pD: 4100, pF: 3700, st: 0, v: 120.4 + i / 1000 }));
    const leaves = recs.map(leafOf); const T = tree(leaves); const root = T[T.length - 1][0].toString('hex');

    const SMALL = QUICK ? [1, 5] : [1, 20];
    const MID = QUICK ? [10, 50] : [20, 400];
    const BULK = QUICK ? [50, 200] : [100, 2000];
    const nSvc = BULK[1] + 200;
    const ops = {
        update: (i) => ft.submitTransaction('UpdateTrustState', `svc-${tag}-${i}`, String(i % 3), String(5000 + (i % 5000)), h(i)),
        anchor: (i) => ft.submitTransaction('AnchorBatch', `batch-${tag}-${i}`, root, String(leaves.length)),
        gate: (i) => ft.submitTransaction('SetAssetGate', `asset-${tag}-${i}`, i % 2 ? 'true' : 'false', String(i % 10000), '3700', h(i)),
        log: (i) => fl.submitTransaction('LogEvidence', `svc-${tag}-${i % 12}`, String(i), '9000', '8500', '4100', '3700', '0', String(120.4 + i / 1000)),
    };
    const res = { tag, date: new Date().toISOString(), node: process.version, channel: CHANNEL, chaincode: CC, rounds: [] };
    try { res.peer_image = execSync(`docker inspect --format '{{.Config.Image}}' ${PEER}`, { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim(); } catch (e) { res.peer_image = null; }
    try { res.orderer_image = execSync("docker inspect --format '{{.Config.Image}}' orderer.example.com", { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim(); } catch (e) { res.orderer_image = null; }

    const run = async (op, conc, n, fn) => {
        const b0 = ledgerBytes();
        const r = await pool(n, conc, fn);
        const b1 = ledgerBytes();
        r.op = op; r.ledger_bytes_delta = (b0 != null && b1 != null) ? b1 - b0 : null;
        r.ledger_bytes_per_tx = r.ledger_bytes_delta != null && r.ok ? r.ledger_bytes_delta / r.ok : null;
        res.rounds.push(r);
        console.log(`${op.padEnd(9)} conc ${String(conc).padStart(3)} n ${String(n).padStart(5)} ok ${String(r.ok).padStart(5)}  ` +
            `TPS ${r.tps.toFixed(1).padStart(6)}  mean ${r.mean_ms.toFixed(0).padStart(5)} ms  p95 ${r.p95_ms.toFixed(0).padStart(5)} ms  ` +
            `${r.ledger_bytes_per_tx != null ? (r.ledger_bytes_per_tx / 1024).toFixed(2) + ' KiB/tx' : ''}` +
            `${Object.keys(r.errors).length ? '  errors ' + JSON.stringify(r.errors) : ''}`);
        fs.mkdirSync(path.dirname(OUT), { recursive: true });
        fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
    };

    if (AUDIT_ONLY) {
        await ft.submitTransaction('AnchorBatch', `audit-${tag}`, root, String(leaves.length));
        await ft.submitTransaction('RegisterService', `svc-${tag}-a`, h('m'));
        await ft.submitTransaction('SetAssetGate', `asset-${tag}-a`, 'true', '4100', '3700', h('a'));
        let good = 0, bad = 0;
        for (let k = 0; k < leaves.length; k += 13) {
            if (txt(await ft.evaluateTransaction('VerifyRecord', `audit-${tag}`, leaves[k].toString('hex'), JSON.stringify(proof(T, k)))) === 'true') good++;
            const tampered = leafOf({ ...recs[k], v: recs[k].v + 1 }).toString('hex');
            if (txt(await ft.evaluateTransaction('VerifyRecord', `audit-${tag}`, tampered, JSON.stringify(proof(T, k)))) === 'false') bad++;
        }
        const ce1 = txt(await ft.evaluateTransaction('CanExecute', `svc-${tag}-a`, `asset-${tag}-a`));
        await ft.submitTransaction('UpdateTrustState', `svc-${tag}-a`, '1', '6000', h('x'));
        const ce2 = txt(await ft.evaluateTransaction('CanExecute', `svc-${tag}-a`, `asset-${tag}-a`));
        let denied = false;
        try { await ft.submitTransaction('UpdateTrustState', `svc-${tag}-a`, '3', '6000', h('y')); } catch (e) { denied = true; }
        const audit = { checked: Math.ceil(leaves.length / 13), valid_accepted: good, tampered_rejected: bad, proof_depth: T.length - 1,
            canExecute_level2: ce1, canExecute_after_downgrade: ce2, out_of_range_rejected: denied, peer_image: res.peer_image };
        fs.writeFileSync(path.join(path.dirname(OUT), 'fabric_audit.json'), JSON.stringify(audit, null, 1));
        console.log('audit', JSON.stringify(audit));
        gw.close(); client.close();
        return;
    }
    await run('register', BULK[0], nSvc, (i) => ft.submitTransaction('RegisterService', `svc-${tag}-${i}`, h('meta' + i)));
    for (const op of ['update', 'anchor', 'gate', 'log']) {
        let off = 0;   // fresh keys per round for anchor/gate/log; updates revisit the registered services
        for (const [conc, n] of [SMALL, MID, BULK]) {
            const o = off;
            await run(op, conc, n, op === 'update' ? ops.update : (i) => ops[op](i + o));
            off += n;
        }
    }
    // read-only calls (no ordering): audit a record and the autonomy check
    await ft.submitTransaction('AnchorBatch', `audit-${tag}`, root, String(leaves.length));
    await ft.submitTransaction('SetAssetGate', `asset-${tag}-audit`, 'true', '4100', '3700', h('a'));
    let good = 0, bad = 0;
    await run('verify', 10, QUICK ? 20 : 200, async (i) => {
        const k = (i * 37) % leaves.length;
        const ok = txt(await ft.evaluateTransaction('VerifyRecord', `audit-${tag}`, leaves[k].toString('hex'), JSON.stringify(proof(T, k))));
        const tampered = leafOf({ ...recs[k], v: recs[k].v + 1 }).toString('hex');
        const no = txt(await ft.evaluateTransaction('VerifyRecord', `audit-${tag}`, tampered, JSON.stringify(proof(T, k))));
        if (ok === 'true') good++; if (no === 'false') bad++;
    });
    res.audit = { valid_accepted: good, tampered_rejected: bad, proof_depth: T.length - 1, leaves: leaves.length };
    await run('canexec', 10, QUICK ? 20 : 200, (i) => ft.evaluateTransaction('CanExecute', `svc-${tag}-${i}`, `asset-${tag}-audit`));
    fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
    console.log('audit', JSON.stringify(res.audit));
    console.log('written', OUT);
    gw.close(); client.close();
}

main().catch((e) => { console.error(e); process.exit(1); });
