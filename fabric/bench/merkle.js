'use strict';
// Sorted-pair SHA-256 Merkle tree, identical to the chaincode's VerifyRecord.
const crypto = require('crypto');
const sha256 = (b) => crypto.createHash('sha256').update(b).digest();
const leafOf = (r) => sha256(Buffer.from(JSON.stringify(r)));
const pair = (a, b) => (Buffer.compare(a, b) < 0 ? sha256(Buffer.concat([a, b])) : sha256(Buffer.concat([b, a])));
function tree(leaves) {
    const L = [leaves];
    while (L[L.length - 1].length > 1) {
        const c = L[L.length - 1]; const n = [];
        for (let i = 0; i < c.length; i += 2) n.push(i + 1 < c.length ? pair(c[i], c[i + 1]) : c[i]);
        L.push(n);
    }
    return L;
}
function proof(L, idx) {
    const p = [];
    for (let l = 0; l < L.length - 1; l++) { const s = idx ^ 1; if (s < L[l].length) p.push(L[l][s].toString('hex')); idx >>= 1; }
    return p;
}
module.exports = { leafOf, tree, proof };
