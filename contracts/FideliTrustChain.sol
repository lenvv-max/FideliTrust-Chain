// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title FideliTrust-Chain: trust registry, trust state and evidence anchoring for digital-twin services
/// @notice Full evidence stays off-chain; the chain keeps (i) service registrations with trust metadata,
///         (ii) autonomy-level transitions, (iii) asset fidelity-gate transitions and (iv) Merkle roots of
///         evidence batches, so that any off-chain record can be audited with a Merkle proof.
contract FideliTrustChain {
    struct Service {
        bytes32 metadataHash;   // hash of the DTaaS description with trust metadata (e.g. AAS / NGSI-LD document)
        uint8 level;            // 0 suspended, 1 human review, 2 bounded autonomy
        uint16 trustBp;         // trust state in basis points (0..10000)
        uint64 updatedAt;
        bool registered;
    }

    struct Asset {
        bool gateOpen;          // fidelity gate: twin in sync and data consistent
        uint16 pDBp;            // conformal p-value of cross-sensor consistency (bp)
        uint16 pFBp;            // conformal p-value of twin fidelity (bp)
        uint64 updatedAt;
    }

    address public oracle;      // trust-evaluation oracle (permissioned)
    mapping(bytes32 => Service) public services;
    mapping(bytes32 => Asset) public assets;
    mapping(uint256 => bytes32) public batchRoot;
    mapping(uint256 => uint32) public batchCount;
    uint256 public nextBatch;

    event ServiceRegistered(bytes32 indexed id, bytes32 metadataHash);
    event TrustTransition(bytes32 indexed id, uint8 fromLevel, uint8 toLevel, uint16 trustBp, bytes32 evidenceHash);
    event GateTransition(bytes32 indexed asset, bool open, uint16 pDBp, uint16 pFBp, bytes32 evidenceHash);
    event BatchAnchored(uint256 indexed batchId, bytes32 root, uint32 count);

    modifier onlyOracle() {
        require(msg.sender == oracle, "not oracle");
        _;
    }

    constructor() {
        oracle = msg.sender;
    }

    function registerService(bytes32 id, bytes32 metadataHash) external onlyOracle {
        require(!services[id].registered, "exists");
        services[id] = Service(metadataHash, 2, 8000, uint64(block.timestamp), true);
        emit ServiceRegistered(id, metadataHash);
    }

    function updateTrustState(bytes32 id, uint8 level, uint16 trustBp, bytes32 evidenceHash) external onlyOracle {
        Service storage s = services[id];
        require(s.registered, "unknown");
        require(level <= 2 && trustBp <= 10000, "range");
        emit TrustTransition(id, s.level, level, trustBp, evidenceHash);
        s.level = level;
        s.trustBp = trustBp;
        s.updatedAt = uint64(block.timestamp);
    }

    function setAssetGate(bytes32 asset, bool open, uint16 pDBp, uint16 pFBp, bytes32 evidenceHash) external onlyOracle {
        assets[asset] = Asset(open, pDBp, pFBp, uint64(block.timestamp));
        emit GateTransition(asset, open, pDBp, pFBp, evidenceHash);
    }

    function anchorBatch(bytes32 root, uint32 count) external onlyOracle returns (uint256 id) {
        id = nextBatch++;
        batchRoot[id] = root;
        batchCount[id] = count;
        emit BatchAnchored(id, root, count);
    }

    /// @notice Autonomy check a DT service (or its consumer) calls before executing an action.
    function canExecute(bytes32 id, bytes32 asset) external view returns (bool) {
        Service storage s = services[id];
        return s.registered && s.level == 2 && assets[asset].gateOpen;
    }

    /// @notice Audit an off-chain evidence record against an anchored batch (sorted-pair keccak Merkle tree).
    function verifyRecord(uint256 batchId, bytes32 leaf, bytes32[] calldata proof) public view returns (bool) {
        bytes32 h = leaf;
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 p = proof[i];
            h = h < p ? keccak256(abi.encodePacked(h, p)) : keccak256(abi.encodePacked(p, h));
        }
        return h == batchRoot[batchId];
    }
}

/// @title Baseline: log every evidence record on-chain (as in "log every interaction" designs)
contract FullEvidenceLog {
    struct Rec {
        uint32 t;
        uint16 sBp;
        uint16 hBp;
        uint16 pDBp;
        uint16 pFBp;
        uint8 status;
        int64 value;
    }

    mapping(bytes32 => mapping(uint32 => Rec)) public recs;
    event Evidence(bytes32 indexed id, uint32 t, uint16 sBp, uint16 hBp, uint16 pDBp, uint16 pFBp, uint8 status, int64 value);

    /// stored + emitted (auditable from contract state)
    function logStored(bytes32 id, uint32 t, uint16 sBp, uint16 hBp, uint16 pDBp, uint16 pFBp, uint8 status, int64 value) external {
        recs[id][t] = Rec(t, sBp, hBp, pDBp, pFBp, status, value);
        emit Evidence(id, t, sBp, hBp, pDBp, pFBp, status, value);
    }

    /// event-only logging (cheapest full on-chain log)
    function logEvent(bytes32 id, uint32 t, uint16 sBp, uint16 hBp, uint16 pDBp, uint16 pFBp, uint8 status, int64 value) external {
        emit Evidence(id, t, sBp, hBp, pDBp, pFBp, status, value);
    }
}
