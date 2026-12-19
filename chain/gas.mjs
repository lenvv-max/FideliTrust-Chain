// E3: compile FideliTrustChain.sol with solc-js, deploy on an in-process ganache EVM, measure gas, verify Merkle proofs.
import fs from "fs";
import solc from "solc";
import ganache from "ganache";
import { ethers } from "ethers";

const SRC = process.argv[2], RECS = process.argv[3], OUTF = process.argv[4];
const input = { language: "Solidity", sources: { "F.sol": { content: fs.readFileSync(SRC, "utf8") } },
  settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: "shanghai",
    outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } } } };
const compiled = JSON.parse(solc.compile(JSON.stringify(input)));
if (compiled.errors) for (const e of compiled.errors) if (e.severity === "error") { console.error(e.formattedMessage); process.exit(1); }
const C = compiled.contracts["F.sol"];

const gp = ganache.provider({ logging: { quiet: true }, chain: { hardfork: "shanghai" }, wallet: { totalAccounts: 2 } });
const provider = new ethers.BrowserProvider(gp);
const signer = await provider.getSigner(0);
async function deploy(name) {
  const f = new ethers.ContractFactory(C[name].abi, C[name].evm.bytecode.object, signer);
  const c = await f.deploy(); const r = await c.deploymentTransaction().wait();
  return [c, Number(r.gasUsed)];
}
const [ft, gDeployFT] = await deploy("FideliTrustChain");
const [fl, gDeployFL] = await deploy("FullEvidenceLog");
let LABEL="";
const gas = async (p) => { try { return Number((await (await p).wait()).gasUsed); } catch (e) { console.error("FAILED at", LABEL, e.shortMessage); process.exit(2); } };
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const id = (k) => ethers.zeroPadValue(ethers.toBeHex(k + 1), 32);
const H = (s) => ethers.keccak256(ethers.toUtf8Bytes(s));

const res = { deploy: { FideliTrustChain: gDeployFT, FullEvidenceLog: gDeployFL } };
LABEL="register"; const reg = []; for (let k = 0; k < 12; k++) reg.push(await gas(ft.registerService(id(k), H("meta" + k))));
res.registerService = mean(reg);
LABEL="update"; const upd = []; for (let i = 0; i < 60; i++) upd.push(await gas(ft.updateTrustState(id(i % 12), i % 3, 5000 + i, H("ev" + i))));
res.updateTrustState = mean(upd);
LABEL="gate"; const gate = []; for (let i = 0; i < 40; i++) gate.push(await gas(ft.setAssetGate(H("asset" + (i % 4)), i % 2 === 0, 100 + i, 200 + i, H("g" + i))));
res.setAssetGate = mean(gate);

// Merkle tree over a real evidence window (sorted-pair keccak, OpenZeppelin-compatible)
const recs = JSON.parse(fs.readFileSync(RECS, "utf8"));
const leafOf = (r) => ethers.solidityPackedKeccak256(["bytes32", "uint32", "uint16", "uint16", "uint16", "uint16", "uint8", "int64"],
  [id(r.id), r.t, r.s, r.h, r.pD, r.pF, r.status, r.value]);
const hp = (a, b) => (BigInt(a) < BigInt(b) ? ethers.keccak256(ethers.concat([a, b])) : ethers.keccak256(ethers.concat([b, a])));
function tree(leaves) { const L = [leaves]; while (L[L.length - 1].length > 1) { const c = L[L.length - 1], n = [];
  for (let i = 0; i < c.length; i += 2) n.push(i + 1 < c.length ? hp(c[i], c[i + 1]) : c[i]); L.push(n); } return L; }
function proof(L, idx) { const p = []; for (let l = 0; l < L.length - 1; l++) { const sib = idx ^ 1; if (sib < L[l].length) p.push(L[l][sib]); idx >>= 1; } return p; }
const leaves = recs.map(leafOf); const L = tree(leaves); const root = L[L.length - 1][0];
LABEL="anchor"; const anc = []; for (let i = 0; i < 30; i++) anc.push(await gas(ft.anchorBatch(i === 0 ? root : H("root" + i), leaves.length)));
res.anchorBatch = mean(anc); res.batch_leaves = leaves.length; res.proof_depth = L.length - 1;
let okAll = true, badAll = true; const vg = [];
for (const idx of [0, 7, 100, 333, 719]) {
  const p = proof(L, idx);
  okAll = okAll && (await ft.verifyRecord(0, leaves[idx], p));
  const tampered = { ...recs[idx], value: recs[idx].value + 1 };
  badAll = badAll && !(await ft.verifyRecord(0, leafOf(tampered), p));
  vg.push(Number(await ft.verifyRecord.estimateGas(0, leaves[idx], p)));
}
res.verify_valid_all_true = okAll; res.verify_tampered_all_false = badAll; res.verifyRecord_gas = mean(vg);
LABEL="logs"; const ls = [], le = [];
for (let i = 0; i < 100; i++) {
  const r = recs[i];
  ls.push(await gas(fl.logStored(id(r.id), r.t + 1000 * i, r.s, r.h, r.pD, r.pF, r.status, r.value, { gasLimit: 1000000 })));
  le.push(await gas(fl.logEvent(id(r.id), r.t, r.s, r.h, r.pD, r.pF, r.status, r.value, { gasLimit: 1000000 })));
}
res.logStored = mean(ls); res.logEvent = mean(le);
res.canExecute_example = await ft.canExecute(id(0), H("asset0"));
fs.writeFileSync(OUTF, JSON.stringify(res, null, 1));
console.log(res);
process.exit(0);
