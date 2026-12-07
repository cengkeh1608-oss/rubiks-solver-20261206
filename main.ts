// Two-phase Rubik's Cube solver (Kociemba's algorithm), written from scratch.
// Phase 1 reduces to the subgroup <U,D,R2,F2,L2,B2> using twist/flip/slice
// coordinates with BFS pruning tables; phase 2 solves inside the subgroup
// optimally (IDA*) using corner/UD-edge/slice permutation coordinates.
// Improvement: after a first complete solution, re-search with a shrinking
// total-move target. All search budgets are node counts, never the clock,
// so two executions produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- cubie model ----------
// Corners URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR FL BL BR.
// A move perm p applies as new[to] = old[p.cp[to]], newOri[to] = oldOri[p.cp[to]] + p.co[to].
const QCP = [
  [3, 0, 1, 2, 4, 5, 6, 7], [4, 1, 2, 0, 7, 5, 6, 3], [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4], [0, 2, 6, 3, 4, 1, 5, 7], [0, 1, 3, 7, 4, 5, 2, 6],
];
const QCO = [
  [0, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 1, 1, 0, 0, 2], [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 2, 0, 0, 2, 1, 0], [0, 0, 1, 2, 0, 0, 2, 1],
];
const QEP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const QEO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// 18 moves: index = face*3 + (power-1); faces U R F D L B; power 1,2,3.
const MCP = [], MCO = [], MEP = [], MEO = [];
for (let f = 0; f < 6; f++) {
  let cp = [0, 1, 2, 3, 4, 5, 6, 7], co = [0, 0, 0, 0, 0, 0, 0, 0];
  let ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let p = 0; p < 3; p++) {
    const ncp = [], nco = [], nep = [], neo = [];
    for (let to = 0; to < 8; to++) { const fr = QCP[f][to]; ncp[to] = cp[fr]; nco[to] = (co[fr] + QCO[f][to]) % 3; }
    for (let to = 0; to < 12; to++) { const fr = QEP[f][to]; nep[to] = ep[fr]; neo[to] = (eo[fr] + QEO[f][to]) & 1; }
    cp = ncp; co = nco; ep = nep; eo = neo;
    MCP.push(Int8Array.from(cp)); MCO.push(Int8Array.from(co));
    MEP.push(Int8Array.from(ep)); MEO.push(Int8Array.from(eo));
  }
}
const P2 = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U U2 U' D D2 D' R2 F2 L2 B2

// ---------- facelet parsing ----------
const CF = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EF = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function parse(s) {
  const cp = new Int8Array(8), co = new Int8Array(8), ep = new Int8Array(12), eo = new Int8Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (s[CF[i][ori]] !== 'U' && s[CF[i][ori]] !== 'D') ori++;
    const c0 = s[CF[i][ori]], c1 = s[CF[i][(ori + 1) % 3]], c2 = s[CF[i][(ori + 2) % 3]];
    for (let j = 0; j < 8; j++) if (CC[j][0] === c0 && CC[j][1] === c1 && CC[j][2] === c2) { cp[i] = j; break; }
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]], b = s[EF[i][1]];
    let done = false;
    for (let j = 0; j < 12; j++) if (EC[j][0] === a && EC[j][1] === b) { ep[i] = j; eo[i] = 0; done = true; break; }
    if (!done) for (let j = 0; j < 12; j++) if (EC[j][0] === b && EC[j][1] === a) { ep[i] = j; eo[i] = 1; break; }
  }
  return { cp, co, ep, eo };
}

// ---------- coordinates ----------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CNK = [];
for (let n = 0; n < 13; n++) { CNK.push([]); for (let k = 0; k < 6; k++) CNK[n][k] = k === 0 ? 1 : n === 0 ? 0 : (CNK[n - 1][k - 1] || 0) + (CNK[n - 1][k] || 0); }

function twistOf(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function flipOf(eo) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; }
function sliceOf(ep) {
  let rank = 0, k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { k++; rank += CNK[i][k]; }
  return rank;
}
function permRank(arr, off, n, base) {
  let rank = 0;
  for (let i = 0; i < n - 1; i++) {
    let cnt = 0;
    const v = arr[off + i] - base;
    for (let j = i + 1; j < n; j++) if (arr[off + j] - base < v) cnt++;
    rank += cnt * FACT[n - 1 - i];
  }
  return rank;
}
function permUnrank(rank, n, out, off, base) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (rank / f) | 0;
    rank -= idx * f;
    out[off + i] = avail.splice(idx, 1)[0] + base;
  }
}

// ---------- move tables ----------
const twistMove = new Int16Array(2187 * 18);
const flipMove = new Int16Array(2048 * 18);
const sliceMove = new Int16Array(495 * 18);
const cornerMove = new Int32Array(40320 * 10);
const cornerMove18 = new Int32Array(40320 * 18);
const udEdgeMove = new Int32Array(40320 * 10);
const slicePermMove = new Int16Array(24 * 10);
{
  const co = new Int8Array(8), nco = new Int8Array(8);
  for (let t = 0; t < 2187; t++) {
    let x = t, sum = 0;
    for (let i = 6; i >= 0; i--) { co[i] = x % 3; sum += co[i]; x = (x / 3) | 0; }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      for (let to = 0; to < 8; to++) nco[to] = (co[MCP[m][to]] + MCO[m][to]) % 3;
      twistMove[t * 18 + m] = twistOf(nco);
    }
  }
  const eo = new Int8Array(12), neo = new Int8Array(12);
  for (let f = 0; f < 2048; f++) {
    let sum = 0;
    for (let i = 0; i < 11; i++) { eo[i] = (f >> (10 - i)) & 1; sum += eo[i]; }
    eo[11] = sum & 1;
    for (let m = 0; m < 18; m++) {
      for (let to = 0; to < 12; to++) neo[to] = (eo[MEP[m][to]] + MEO[m][to]) & 1;
      flipMove[f * 18 + m] = flipOf(neo);
    }
  }
  const ep = new Int8Array(12), nep = new Int8Array(12);
  for (let s = 0; s < 495; s++) {
    let rank = s;
    const pos = [];
    for (let k = 4; k >= 1; k--) {
      let p = k - 1;
      while (CNK[p + 1][k] <= rank) p++;
      rank -= CNK[p][k];
      pos.push(p);
    }
    pos.reverse();
    let si = 0, ui = 0;
    for (let i = 0; i < 12; i++) ep[i] = pos.includes(i) ? 8 + si++ : ui++;
    for (let m = 0; m < 18; m++) {
      for (let to = 0; to < 12; to++) nep[to] = ep[MEP[m][to]];
      sliceMove[s * 18 + m] = sliceOf(nep);
    }
  }
  const cp = new Int8Array(8), ncp = new Int8Array(8);
  for (let c = 0; c < 40320; c++) {
    permUnrank(c, 8, cp, 0, 0);
    for (let m = 0; m < 18; m++) {
      for (let to = 0; to < 8; to++) ncp[to] = cp[MCP[m][to]];
      cornerMove18[c * 18 + m] = permRank(ncp, 0, 8, 0);
    }
    for (let mi = 0; mi < 10; mi++) cornerMove[c * 10 + mi] = cornerMove18[c * 18 + P2[mi]];
  }
  for (let e = 0; e < 40320; e++) {
    permUnrank(e, 8, ep, 0, 0);
    for (let i = 8; i < 12; i++) ep[i] = i;
    for (let mi = 0; mi < 10; mi++) {
      const m = P2[mi];
      for (let to = 0; to < 12; to++) nep[to] = ep[MEP[m][to]];
      udEdgeMove[e * 10 + mi] = permRank(nep, 0, 8, 0);
    }
  }
  for (let sp = 0; sp < 24; sp++) {
    for (let i = 0; i < 8; i++) ep[i] = i;
    permUnrank(sp, 4, ep, 8, 8);
    for (let mi = 0; mi < 10; mi++) {
      const m = P2[mi];
      for (let to = 0; to < 12; to++) nep[to] = ep[MEP[m][to]];
      slicePermMove[sp * 10 + mi] = permRank(nep, 8, 4, 8);
    }
  }
}

// ---------- pruning tables (BFS) ----------
function bfsPair(sizeA, sizeB, startA, startB, moveA, moveB, nMoves) {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const q = new Int32Array(sizeA * sizeB);
  let qh = 0, qt = 0;
  const start = startA * sizeB + startB;
  dist[start] = 0; q[qt++] = start;
  while (qh < qt) {
    const cur = q[qh++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = dist[cur] + 1;
    for (let m = 0; m < nMoves; m++) {
      const nidx = moveA[a * nMoves + m] * sizeB + moveB[b * nMoves + m];
      if (dist[nidx] === 255) { dist[nidx] = d; q[qt++] = nidx; }
    }
  }
  return dist;
}
const pTwistSlice = bfsPair(2187, 495, 0, 494, twistMove, sliceMove, 18);
const pFlipSlice = bfsPair(2048, 495, 0, 494, flipMove, sliceMove, 18);
const pTwistFlip = bfsPair(2187, 2048, 0, 0, twistMove, flipMove, 18);
const pCornerSlice = bfsPair(40320, 24, 0, 0, cornerMove, slicePermMove, 10);
const pEdgeSlice = bfsPair(40320, 24, 0, 0, udEdgeMove, slicePermMove, 10);

// slicePerm18: order of the 4 slice cubies among the slice positions they occupy,
// as a function of (slice coord, that order, move). Well-defined because a move's
// effect on slice-cubie order depends only on the slice positions, not on UD cubies.
const slicePerm18 = new Int16Array(495 * 24 * 18);
{
  const ep = new Int8Array(12), nep = new Int8Array(12), tmp = new Int8Array(4);
  const slicePosOf = (e) => { const p = []; for (let i = 0; i < 12; i++) if (e[i] >= 8) p.push(i); return p; };
  for (let s = 0; s < 495; s++) {
    let rank = s;
    const pos = [];
    for (let k = 4; k >= 1; k--) { let p = k - 1; while (CNK[p + 1][k] <= rank) p++; rank -= CNK[p][k]; pos.push(p); }
    pos.reverse();
    for (let sp = 0; sp < 24; sp++) {
      permUnrank(sp, 4, tmp, 0, 8);
      let si = 0, ui = 0;
      for (let i = 0; i < 12; i++) ep[i] = pos.includes(i) ? tmp[si++] : ui++;
      for (let m = 0; m < 18; m++) {
        for (let to = 0; to < 12; to++) nep[to] = ep[MEP[m][to]];
        const np = slicePosOf(nep);
        for (let i = 0; i < 4; i++) tmp[i] = nep[np[i]];
        slicePerm18[(s * 24 + sp) * 18 + m] = permRank(tmp, 0, 4, 8);
      }
    }
  }
}
// Min moves to reach (cornerPerm=0, slice=494): corners solved and slice edges
// in the slice. Valid lower bound on remaining total moves mid-phase-1.
// Level BFS with frontier counting-sorted by corner perm for cache locality.
const csDist = (() => {
  const dist = new Uint8Array(40320 * 495).fill(255);
  let frontier = new Int32Array(40320 * 495);
  let next = new Int32Array(40320 * 495);
  const sorted = new Int32Array(40320 * 495);
  const bucket = new Int32Array(40321);
  let fn = 0;
  dist[494] = 0; frontier[fn++] = 494;
  let d = 0;
  while (fn > 0) {
    d++;
    bucket.fill(0);
    for (let i = 0; i < fn; i++) bucket[(frontier[i] >> 9) + 1]++;
    for (let c = 0; c < 40320; c++) bucket[c + 1] += bucket[c];
    for (let i = 0; i < fn; i++) { const v = frontier[i]; sorted[bucket[v >> 9]++] = v; }
    let nn = 0;
    for (let i = 0; i < fn; i++) {
      const cur = sorted[i];
      const c = cur >> 9, s = cur & 511;
      const cBase = c * 18, sBase = s * 18;
      for (let m = 0; m < 18; m++) {
        const nc = cornerMove18[cBase + m], ns = sliceMove[sBase + m];
        const nidx = nc * 495 + ns;
        if (dist[nidx] === 255) { dist[nidx] = d; next[nn++] = (nc << 9) | ns; }
      }
    }
    const tmp = frontier; frontier = next; next = tmp; fn = nn;
  }
  return dist;
})();

// Over-approximated BFS bounds. ue' = order of the 8 UD cubies among the 8
// non-slice positions; sp' = order of slice cubies among slice positions.
// A move's effect on ue' depends only on (slice coord, ue', move) through a
// slot permutation; likewise sp'. Marginalizing the slice coord gives
// over-approximated transition graphs whose BFS distances lower-bound the
// true remaining moves (a solved cube needs ue'=0, sp'=0, cornerPerm=0).
// Packed permutations of 0..7 (3 bits each) for fast slot-table building.
const packedSeq = new Int32Array(40320);
{
  const tmp = new Int8Array(8);
  for (let u = 0; u < 40320; u++) {
    permUnrank(u, 8, tmp, 0, 0);
    let p = 0;
    for (let j = 0; j < 8; j++) p |= tmp[j] << (3 * j);
    packedSeq[u] = p;
  }
}
function rankPacked(p) {
  const a0 = p & 7, a1 = (p >> 3) & 7, a2 = (p >> 6) & 7, a3 = (p >> 9) & 7;
  const a4 = (p >> 12) & 7, a5 = (p >> 15) & 7, a6 = (p >> 18) & 7, a7 = (p >> 21) & 7;
  let r = 0;
  r += ((a1 < a0) + (a2 < a0) + (a3 < a0) + (a4 < a0) + (a5 < a0) + (a6 < a0) + (a7 < a0)) * 5040;
  r += ((a2 < a1) + (a3 < a1) + (a4 < a1) + (a5 < a1) + (a6 < a1) + (a7 < a1)) * 720;
  r += ((a3 < a2) + (a4 < a2) + (a5 < a2) + (a6 < a2) + (a7 < a2)) * 120;
  r += ((a4 < a3) + (a5 < a3) + (a6 < a3) + (a7 < a3)) * 24;
  r += ((a5 < a4) + (a6 < a4) + (a7 < a4)) * 6;
  r += ((a6 < a5) + (a7 < a5)) * 2;
  r += (a7 < a6);
  return r;
}

const slotMapId = new Int16Array(495 * 18);
const slotTables = [];
{
  const seen = new Map();
  const slicePos = (s) => {
    let rank = s; const pos = [];
    for (let k = 4; k >= 1; k--) { let p = k - 1; while (CNK[p + 1][k] <= rank) p++; rank -= CNK[p][k]; pos.push(p); }
    return pos.reverse();
  };
  for (let s = 0; s < 495; s++) {
    const S = slicePos(s);
    const O = [];
    for (let i = 0; i < 12; i++) if (!S.includes(i)) O.push(i);
    for (let m = 0; m < 18; m++) {
      const Op = [];
      for (let to = 0; to < 12; to++) if (!S.includes(MEP[m][to])) Op.push(to);
      const idx = Op.map((to) => O.indexOf(MEP[m][to]));
      const key = idx.join(',');
      let id = seen.get(key);
      if (id === undefined) {
        id = slotTables.length;
        seen.set(key, id);
        const tab = new Int32Array(40320);
        const sh = idx.map((v) => 3 * v);
        for (let u = 0; u < 40320; u++) {
          const p = packedSeq[u];
          const np = ((p >> sh[0]) & 7) | (((p >> sh[1]) & 7) << 3) | (((p >> sh[2]) & 7) << 6) | (((p >> sh[3]) & 7) << 9)
            | (((p >> sh[4]) & 7) << 12) | (((p >> sh[5]) & 7) << 15) | (((p >> sh[6]) & 7) << 18) | (((p >> sh[7]) & 7) << 21);
          tab[u] = rankPacked(np);
        }
        slotTables.push(tab);
      }
      slotMapId[s * 18 + m] = id;
    }
  }
}
const slotTrans = [];
for (let i = 0; i < 495 * 18; i++) slotTrans.push(slotTables[slotMapId[i]]);
// Corner pattern database: min moves to solve corners (perm + twist) ignoring
// edges. Exact BFS over 40320 x 2187 states; the strongest single bound.
const cornerPDB = (() => {
  const dist = new Uint8Array(40320 * 2187).fill(255);
  const cm2187 = new Int32Array(40320 * 18);
  for (let i = 0; i < cm2187.length; i++) cm2187[i] = cornerMove18[i] * 2187;
  let cap = 1 << 25;
  let frontier = new Int32Array(cap);
  let sorted = new Int32Array(cap);
  const bucket = new Int32Array(40321);
  let fn = 0;
  dist[0] = 0; frontier[fn++] = 0;
  let d = 0;
  while (fn > 0 && d < 9) {
    d++;
    if (fn > sorted.length) sorted = new Int32Array(fn * 2);
    bucket.fill(0);
    for (let i = 0; i < fn; i++) bucket[(frontier[i] >> 12) + 1]++;
    for (let c = 0; c < 40320; c++) bucket[c + 1] += bucket[c];
    for (let i = 0; i < fn; i++) { const v = frontier[i]; sorted[bucket[v >> 12]++] = v; }
    let nn = 0;
    for (let i = 0; i < fn; i++) {
      const cur = sorted[i];
      const c = cur >> 12, t = cur & 4095;
      const cBase = c * 18, tBase = t * 18;
      for (let m = 0; m < 18; m++) {
        const nt = twistMove[tBase + m];
        const nidx = cm2187[cBase + m] + nt;
        if (dist[nidx] === 255) {
          dist[nidx] = d;
          if (nn === cap) { const nf2 = new Int32Array(cap * 2); nf2.set(frontier); frontier = nf2; cap *= 2; }
          frontier[nn++] = (cornerMove18[cBase + m] << 12) | nt;
        }
      }
    }
    fn = nn;
  }
  for (let i = 0; i < dist.length; i++) if (dist[i] === 255) dist[i] = 10;
  return dist;
})();
const cspDist = (() => {
  // S(sp', m): possible sp'' values over all slice coords.
  const S = [];
  for (let sp = 0; sp < 24; sp++) {
    S.push([]);
    for (let m = 0; m < 18; m++) {
      const set = new Set();
      for (let s = 0; s < 495; s++) set.add(slicePerm18[(s * 24 + sp) * 18 + m]);
      S[sp].push([...set]);
    }
  }
  const dist = new Uint8Array(40320 * 24).fill(255);
  const q = new Int32Array(40320 * 24);
  let qh = 0, qt = 0;
  dist[0] = 0; q[qt++] = 0;
  while (qh < qt) {
    const cur = q[qh++];
    const c = (cur / 24) | 0, sp = cur % 24;
    const d = dist[cur] + 1;
    for (let m = 0; m < 18; m++) {
      const nc = cornerMove18[c * 18 + m];
      for (const nsp of S[sp][m]) {
        const nidx = nc * 24 + nsp;
        if (dist[nidx] === 255) { dist[nidx] = d; q[qt++] = nidx; }
      }
    }
  }
  return dist;
})();


const h2 = (c, e, sp) => Math.max(pCornerSlice[c * 24 + sp], pEdgeSlice[e * 24 + sp]);

// ---------- search ----------
let nodes = 0, nodeBudget = 0, aborted = false, subAborted = false, sol2Len = 0;

function dfs2(c, e, sp, depth, maxDepth, prevFace, prevAxis, path, limit) {
  if (c === 0 && e === 0 && sp === 0) { sol2Len = depth; return true; }
  if (depth === maxDepth) return false;
  if (h2(c, e, sp) > maxDepth - depth) return false;
  if (++nodes > limit) { if (nodes > nodeBudget) aborted = true; else subAborted = true; return false; }
  // Children ordered by h2 ascending (best first), typed arrays, no allocation.
  const oMi = o2Mi[depth], oNh = o2Nh[depth], oNc = o2Nc[depth], oNe = o2Ne[depth], oNsp = o2Nsp[depth];
  let cnt = 0;
  const cBase = c * 10, eBase = e * 10, spBase = sp * 10;
  for (let mi = 0; mi < 10; mi++) {
    const m = P2[mi];
    const face = FACE[m], axis = AXIS[m];
    if (face === prevFace) continue;
    if (axis === prevAxis && face < prevFace) continue;
    const nc = cornerMove[cBase + mi], ne = udEdgeMove[eBase + mi], nsp = slicePermMove[spBase + mi];
    const nh = h2(nc, ne, nsp);
    if (nh > maxDepth - depth - 1) continue;
    let i = cnt++;
    while (i > 0 && oNh[i - 1] > nh) { oMi[i] = oMi[i - 1]; oNh[i] = oNh[i - 1]; oNc[i] = oNc[i - 1]; oNe[i] = oNe[i - 1]; oNsp[i] = oNsp[i - 1]; i--; }
    oMi[i] = mi; oNh[i] = nh; oNc[i] = nc; oNe[i] = ne; oNsp[i] = nsp;
  }
  for (let i = 0; i < cnt; i++) {
    const m = P2[oMi[i]];
    path[depth] = m;
    if (dfs2(oNc[i], oNe[i], oNsp[i], depth + 1, maxDepth, FACE[m], AXIS[m], path, limit)) return true;
    if (aborted || subAborted) return false;
  }
  return false;
}
const o2Mi = [], o2Nh = [], o2Nc = [], o2Ne = [], o2Nsp = [];
for (let d = 0; d < 32; d++) { o2Mi.push(new Int8Array(10)); o2Nh.push(new Int8Array(10)); o2Nc.push(new Int32Array(10)); o2Ne.push(new Int32Array(10)); o2Nsp.push(new Int8Array(10)); }

// IDA* phase 2: optimal solution with length <= maxDepth, or null.
// Gives up (null, subAborted) when the node limit is hit.
function solve2(c, e, sp, maxDepth, limit) {
  const path = new Int8Array(32);
  subAborted = false;
  for (let d = h2(c, e, sp); d <= maxDepth; d++) {
    if (dfs2(c, e, sp, 0, d, -1, -1, path, limit)) return Array.from(path.slice(0, d));
    if (aborted || subAborted) return null;
  }
  return null;
}

// Any phase-2 solution with length <= maxDepth (single capped DFS, no optimality proof).
function solve2Any(c, e, sp, maxDepth, limit) {
  const path = new Int8Array(32);
  subAborted = false;
  if (dfs2(c, e, sp, 0, maxDepth, -1, -1, path, limit)) return Array.from(path.slice(0, sol2Len));
  return null;
}

const MAXD = 26;

// Excursion search: DFS over phase-1 coordinates with one allowed pass through
// the subgroup. At every subgroup state, onGoal(depth, path, cperm, sp, ue)
// tries a phase-2 finish. From a subgroup state only leaving moves (quarter
// turns of R, F, L, B) expand, and only once (exc flag); phase-2 moves from a
// subgroup state are phase 2's job, not the prefix's. Prunes: depth + bound >
// pruneCap (total cap), depth + h1 > d1max (must reach the subgroup in time).
let pruneCap = 32;
const LEAVE = [3, 5, 6, 8, 12, 14, 15, 17];
const FACE = new Int8Array(18), AXIS = new Int8Array(18);
for (let m = 0; m < 18; m++) { FACE[m] = (m / 3) | 0; AXIS[m] = FACE[m] % 3; }
// Transposition table: prune a state revisited at >= the depth of its first
// visit in this search (the first visit explored a superset of children,
// since pruneCap only tightens). Keyed by full coordinates + prevFace + exc.
const TT_SIZE = 1 << 22, TT_MASK = TT_SIZE - 1;
const ttK1 = new Uint32Array(TT_SIZE);
const ttK2 = new Uint32Array(TT_SIZE);
const ttK3 = new Uint32Array(TT_SIZE);
const ttD = new Uint8Array(TT_SIZE);
const ttGenArr = new Uint32Array(TT_SIZE);
let ttGen = 0;
const chM = [], chT = [], chF = [], chS = [], chC = [], chH = [], chSP = [], chUE = [], chIX = [];
for (let d = 0; d <= MAXD; d++) {
  chM.push(new Int8Array(18)); chT.push(new Int16Array(18)); chF.push(new Int16Array(18));
  chS.push(new Int16Array(18)); chC.push(new Int32Array(18)); chH.push(new Int8Array(18)); chSP.push(new Int8Array(18)); chUE.push(new Int32Array(18)); chIX.push(new Int8Array(18));
}
function dfsX(depth, d1max, t, f, s, cperm, sp, ue, exc, prevFace, prevAxis, path, onGoal, allowExc, segLen) {
  const inSub = t === 0 && f === 0 && s === 494;
  if (inSub) {
    if (onGoal(depth, path, cperm, sp, ue)) return true;
    if (aborted || !allowExc || exc === 1 || depth === d1max) return aborted;
  } else if (depth === d1max) return false;
  if (++nodes > nodeBudget) { aborted = true; return true; }
  {
    const k1 = (t * 2048 + f) * 495 + s;
    const k2 = cperm * 24 + sp;
    const k3 = ue * 256 + (prevFace + 1) * 32 + exc * 16 + (exc === 1 ? segLen : 0);
    let h = (Math.imul(k1, 2654435761) ^ Math.imul(k2, 40503) ^ Math.imul(k3, 97)) & TT_MASK;
    let seen = false;
    while (true) {
      if (ttGenArr[h] !== ttGen) { ttGenArr[h] = ttGen; ttK1[h] = k1; ttK2[h] = k2; ttK3[h] = k3; ttD[h] = depth; break; }
      if (ttK1[h] === k1 && ttK2[h] === k2 && ttK3[h] === k3) { if (ttD[h] <= depth) seen = true; else ttD[h] = depth; break; }
      h = (h + 1) & TT_MASK;
    }
    if (seen) return false;
  }
  const ms = chM[depth], ts = chT[depth], fs = chF[depth], ss = chS[depth], cs = chC[depth], hs = chH[depth], sps = chSP[depth], ues = chUE[depth], ix = chIX[depth];
  let cnt = 0;
  const nMoves = inSub ? 8 : 18;
  const tBase = t * 18, fBase = f * 18, sBase = s * 18, cBase = cperm * 18, spBase = (s * 24 + sp) * 18;
  for (let mi = 0; mi < nMoves; mi++) {
    const m = inSub ? LEAVE[mi] : mi;
    const face = FACE[m], axis = AXIS[m];
    if (face === prevFace) continue;
    if (axis === prevAxis && face < prevFace) continue;
    const nt = twistMove[tBase + m], nf = flipMove[fBase + m], ns = sliceMove[sBase + m];
    let nh = pTwistSlice[nt * 495 + ns];
    const hB = pFlipSlice[nf * 495 + ns]; if (hB > nh) nh = hB;
    const hC = pTwistFlip[nt * 2048 + nf]; if (hC > nh) nh = hC;
    if (depth + 1 + nh > d1max) continue;
    if (exc === 1 && segLen + 1 + nh > 8) continue; // excursion segment cap
    const nc = cornerMove18[cBase + m];
    const nsp = slicePerm18[spBase + m];
    const nue = slotTrans[sBase + m][ue];
    let bound = nh;
    const cpd = cornerPDB[nc * 2187 + nt]; if (cpd > bound) bound = cpd;
    if (depth + 1 + bound > pruneCap) continue;
    const csd = csDist[nc * 495 + ns]; if (csd > bound) bound = csd;
    if (depth + 1 + bound > pruneCap) continue;
    const cspd = cspDist[nc * 24 + nsp]; if (cspd > bound) bound = cspd;
    if (depth + 1 + bound > pruneCap) continue;
    ms[cnt] = m; ts[cnt] = nt; fs[cnt] = nf; ss[cnt] = ns; cs[cnt] = nc; hs[cnt] = bound; sps[cnt] = nsp; ues[cnt] = nue;
    let i = cnt++;
    while (i > 0 && hs[ix[i - 1]] > bound) { ix[i] = ix[i - 1]; i--; }
    ix[i] = cnt - 1;
  }
  const childExc = inSub ? 1 : exc;
  const childSeg = inSub ? 1 : segLen + 1;
  for (let i = 0; i < cnt; i++) {
    const k = ix[i];
    const m = ms[k];
    path[depth] = m;
    if (dfsX(depth + 1, d1max, ts[k], fs[k], ss[k], cs[k], sps[k], ues[k], childExc, FACE[m], AXIS[m], path, onGoal, allowExc, childSeg)) return true;
    if (aborted) return true;
  }
  return false;
}

function slicePermOf(ep) {
  const tmp = new Int8Array(4);
  let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) tmp[k++] = ep[i];
  return permRank(tmp, 0, 4, 8);
}
function udPermOf(ep) {
  const tmp = new Int8Array(8);
  let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] < 8) tmp[k++] = ep[i];
  return permRank(tmp, 0, 8, 0);
}
function loadCube(cube) {
  return [twistOf(cube.co), flipOf(cube.eo), sliceOf(cube.ep), permRank(cube.cp, 0, 8, 0), slicePermOf(cube.ep), udPermOf(cube.ep)];
}

// First complete solution: strict two-phase, stop at the first phase-2 finish.
function quickSolve(cube, budget) {
  const [t0, f0, s0, c0, sp0, ue0] = loadCube(cube);
  nodes = 0; nodeBudget = budget; aborted = false; pruneCap = 32; ttGen++;
  let best = null;
  const path = new Int8Array(MAXD);
  dfsX(0, 12, t0, f0, s0, c0, sp0, ue0, 0, -1, -1, path, (depth, p1, cperm, sp, ue) => {
    let sol2 = solve2Any(cperm, ue, sp, 16, Math.min(nodeBudget, nodes + 150000));
    if (!sol2 && !aborted) sol2 = solve2Any(cperm, ue, sp, 20, Math.min(nodeBudget, nodes + 250000));
    if (sol2) { best = [...p1.slice(0, depth), ...sol2]; return true; }
    return aborted;
  }, false, 0);
  return best;
}

// Short excursion segment search: from a subgroup state A, leave the subgroup
// and return within 5 moves to a subgroup state B; try phase 2 from B.
function dfsSeg(seg, dA, t, f, s, cperm, sp, ue, prevFace, prevAxis, segPath, ctx) {
  if (seg >= 2 && t === 0 && f === 0 && s === 494) {
    const total = dA + seg;
    const h = h2(cperm, ue, sp);
    if (total + h <= ctx.cur.length + 1) {
      const key = (cperm * 24 + sp) * 40320 + ue;
      const prev = ctx.seenB.get(key);
      if (prev === undefined || prev > total) {
        ctx.seenB.set(key, total);
        ctx.goalsB.push([total + h, total, cperm, sp, ue, [...ctx.pathA, ...segPath.slice(0, seg)]]);
        if (total + h < ctx.cur.length) {
          const sol2 = solve2Any(cperm, ue, sp, ctx.cur.length - 1 - total, Math.min(nodeBudget, nodes + 100000));
          if (sol2) { ctx.cur = [...ctx.pathA, ...segPath.slice(0, seg), ...sol2]; ctx.improved = true; }
        }
      }
    }
    return aborted;
  }
  if (seg === 5) return false;
  if (++nodes > nodeBudget) { aborted = true; return true; }
  const tBase = t * 18, fBase = f * 18, sBase = s * 18, cBase = cperm * 18, spBase = (s * 24 + sp) * 18;
  const cap = ctx.cur.length - 1;
  const nMoves = seg === 0 ? 8 : 18;
  for (let mi = 0; mi < nMoves; mi++) {
    const m = seg === 0 ? LEAVE[mi] : mi;
    const face = FACE[m], axis = AXIS[m];
    if (face === prevFace) continue;
    if (axis === prevAxis && face < prevFace) continue;
    const nt = twistMove[tBase + m], nf = flipMove[fBase + m], ns = sliceMove[sBase + m];
    let nh = pTwistSlice[nt * 495 + ns];
    const hB = pFlipSlice[nf * 495 + ns]; if (hB > nh) nh = hB;
    const hC = pTwistFlip[nt * 2048 + nf]; if (hC > nh) nh = hC;
    if (seg + 1 + nh > 5) continue;
    const nc = cornerMove18[cBase + m];
    const nsp = slicePerm18[spBase + m];
    const nue = slotTrans[sBase + m][ue];
    let bound = nh;
    const cpd = cornerPDB[nc * 2187 + nt]; if (cpd > bound) bound = cpd;
    if (dA + seg + 1 + bound > cap) continue;
    const csd = csDist[nc * 495 + ns]; if (csd > bound) bound = csd;
    if (dA + seg + 1 + bound > cap) continue;
    segPath[seg] = m;
    if (dfsSeg(seg + 1, dA, nt, nf, ns, nc, nsp, nue, face, axis, segPath, ctx)) return true;
    if (aborted) return true;
  }
  return false;
}

// Stage 1+2: enumerate strict subgroup goals with inline phase-2 attempts
// (pruneCap tightens on gains), then run short excursion segments from the
// collected goals (two rounds; round 2 segments start from round 1 returns).
function improveAll(cube, best, budget1, budget2) {
  const [t0, f0, s0, c0, sp0, ue0] = loadCube(cube);
  let cur = best;
  const path = new Int8Array(MAXD);
  nodes = 0; nodeBudget = budget1; aborted = false; ttGen++;
  pruneCap = cur.length - 1;
  const goalsA = [];
  const seenA = new Map();
  dfsX(0, 12, t0, f0, s0, c0, sp0, ue0, 0, -1, -1, path, (depth, p1, cperm, sp, ue) => {
    const key = (cperm * 24 + sp) * 40320 + ue;
    const prev = seenA.get(key);
    if (prev === undefined || prev > depth) {
      seenA.set(key, depth);
      if (depth <= cur.length - 3) goalsA.push([depth + h2(cperm, ue, sp), depth, cperm, sp, ue, Array.from(p1.slice(0, depth))]);
    }
    if (depth + h2(cperm, ue, sp) >= cur.length) return false;
    if (prev !== undefined && prev <= depth) return false;
    const sol2 = solve2Any(cperm, ue, sp, cur.length - 1 - depth, Math.min(nodeBudget, nodes + 100000));
    if (sol2) {
      cur = [...p1.slice(0, depth), ...sol2];
      pruneCap = cur.length - 1;
    }
    return aborted;
  }, false, 0);
  // Segment rounds.
  nodes = 0; nodeBudget = budget2; aborted = false;
  goalsA.sort((a, b) => a[0] - b[0]);
  const ctx = { cur, seenB: new Map(), pathA: null, improved: false, goalsB: [] };
  const segPath = new Int8Array(8);
  let frontier = goalsA;
  for (let round = 0; round < 2 && !aborted; round++) {
    ctx.goalsB = [];
    for (const g of frontier) {
      if (aborted) break;
      const dA = g[1];
      if (dA + 2 >= ctx.cur.length) continue;
      ctx.pathA = g[5];
      const lastM = dA > 0 ? g[5][dA - 1] : -1;
      dfsSeg(0, dA, 0, 0, 494, g[2], g[3], g[4], lastM >= 0 ? FACE[lastM] : -1, lastM >= 0 ? AXIS[lastM] : -1, segPath, ctx);
    }
    frontier = ctx.goalsB.sort((a, b) => a[0] - b[0]);
    if (!frontier.length) break;
  }
  return ctx.cur;
}

// Tree excursion: full DFS with one subgroup pass-through (segment cap 8),
// phase-2 attempts inline at subgroup states, pruneCap tightens on gains.
function improveTree(cube, best, budget) {
  const [t0, f0, s0, c0, sp0, ue0] = loadCube(cube);
  nodes = 0; nodeBudget = budget; aborted = false; ttGen++;
  let cur = best;
  pruneCap = cur.length - 1;
  const path = new Int8Array(MAXD);
  const tried = new Map();
  dfsX(0, 16, t0, f0, s0, c0, sp0, ue0, 0, -1, -1, path, (depth, p1, cperm, sp, ue) => {
    if (depth + h2(cperm, ue, sp) >= cur.length) return false;
    const key = (cperm * 24 + sp) * 40320 + ue;
    const prev = tried.get(key);
    if (prev !== undefined && prev <= depth) return false;
    tried.set(key, depth);
    const sol2 = solve2Any(cperm, ue, sp, cur.length - 1 - depth, Math.min(nodeBudget, nodes + 100000));
    if (sol2) {
      cur = [...p1.slice(0, depth), ...sol2];
      pruneCap = cur.length - 1;
    }
    return aborted;
  }, true, 0);
  return cur;
}

function verify(cube, moves) {
  const cp = Int8Array.from(cube.cp), co = Int8Array.from(cube.co);
  const ep = Int8Array.from(cube.ep), eo = Int8Array.from(cube.eo);
  const ncp = new Int8Array(8), nco = new Int8Array(8), nep = new Int8Array(12), neo = new Int8Array(12);
  for (const m of moves) {
    for (let to = 0; to < 8; to++) { const fr = MCP[m][to]; ncp[to] = cp[fr]; nco[to] = (co[fr] + MCO[m][to]) % 3; }
    for (let to = 0; to < 12; to++) { const fr = MEP[m][to]; nep[to] = ep[fr]; neo[to] = (eo[fr] + MEO[m][to]) & 1; }
    cp.set(ncp); co.set(nco); ep.set(nep); eo.set(neo);
  }
  for (let i = 0; i < 8; i++) if (cp[i] !== i || co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (ep[i] !== i || eo[i] !== 0) return false;
  return true;
}

const FACES = 'URFDLB';
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------- main ----------
const ids = readdirSync(IN).sort().filter((id) => existsSync(join(IN, id, 'cube.txt')));
const cubes = ids.map((id) => parse(readFileSync(join(IN, id, 'cube.txt'), 'utf8').trim()));

const QUICK_BUDGET = 150000;
const STAGE1_BUDGET = 500000;
const SEG_BUDGET = 300000;
const TREE_BUDGET = 700000;

const solutions = cubes.map((cube) => quickSolve(cube, QUICK_BUDGET));
for (let i = 0; i < cubes.length; i++) {
  if (solutions[i]) solutions[i] = improveAll(cubes[i], solutions[i], STAGE1_BUDGET, SEG_BUDGET);
}
for (let i = 0; i < cubes.length; i++) {
  if (solutions[i] && solutions[i].length > 17) solutions[i] = improveTree(cubes[i], solutions[i], TREE_BUDGET);
}

for (let i = 0; i < ids.length; i++) {
  let sol = solutions[i];
  if (!sol || !verify(cubes[i], sol)) sol = quickSolve(cubes[i], 2000000);
  const text = sol && verify(cubes[i], sol) ? sol.map(moveName).join(' ') : '';
  mkdirSync(join(OUT, ids[i]), { recursive: true });
  writeFileSync(join(OUT, ids[i], 'solution.txt'), text + '\n');
}
