#!/usr/bin/env bash
# Deploy FideliTrust-Chain on the Hyperledger Fabric test-network (2 orgs, Raft orderer) and benchmark it.
# Needs: Docker running inside WSL2 (Docker Desktop with WSL integration, or docker-ce), Node.js >= 18, curl, jq.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FS="${FABRIC_SAMPLES:-$HOME/fabric-samples}"
QUICK="${1:-}"

docker info >/dev/null 2>&1 || { echo "Docker is not running. Start Docker Desktop (WSL integration) or 'sudo service docker start'."; exit 1; }

if [ ! -d "$FS/test-network" ]; then
  echo ">> Installing fabric-samples, binaries and Docker images into $(dirname "$FS")"
  mkdir -p "$(dirname "$FS")" && cd "$(dirname "$FS")"
  curl -sSLO https://raw.githubusercontent.com/hyperledger/fabric/main/scripts/install-fabric.sh
  chmod +x install-fabric.sh
  ./install-fabric.sh docker samples binary
fi

cd "$FS/test-network"
export PATH="$FS/bin:$PATH"
echo ">> Fresh test-network"
./network.sh down >/dev/null 2>&1 || true
./network.sh up createChannel -c mychannel
echo ">> Deploying chaincode 'fidelitrust' (Node.js)"
./network.sh deployCC -c mychannel -ccn fidelitrust -ccp "$HERE/chaincode" -ccl javascript

echo ">> Block cutting parameters used by the orderer (reported in the paper)"
grep -A4 "^    BatchTimeout\|BatchSize:" "$FS/test-network/configtx/configtx.yaml" | head -12 || true

cd "$HERE/bench"
npm install --silent
FABRIC_SAMPLES="$FS" node bench.js $QUICK
[ "$QUICK" = "--audit-only" ] || python3 "$HERE/summarize.py"
docker exec peer0.org1.example.com peer version | tee "$HERE/../results/fabric_version.txt" || true
echo ">> Done. Send me results/fabric_bench.json and results/fabric_summary.json"
echo ">> Stop the network afterwards with: cd $FS/test-network && ./network.sh down"
