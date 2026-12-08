// Folds two consecutive segments of one request: A (earlier positions) then B.
// Public outputs, one u32 per slot, as `gpt2::segment_public` writes them:
//   request fingerprint (8 slots), start, end, incoming cache hash (8), outgoing cache hash (8)
template AggregatePublics(nPublicsAgg) {
    signal output aggregated_publics[nPublicsAgg];
    signal input a_publics[ZISK_PUBLICS()];
    signal input b_publics[ZISK_PUBLICS()];

    var REQUEST = 0;
    var START = 8;
    var END = 9;
    var INCOMING = 10;
    var OUTGOING = 18;
    var HASH = 8; // slots per SHA-256

    // Stitch: same request, B starts where A ended, from the cache A handed on
    a_publics[END] === b_publics[START];
    for (var i = 0; i < HASH; i++) {
        a_publics[REQUEST + i] === b_publics[REQUEST + i];
        a_publics[OUTGOING + i] === b_publics[INCOMING + i];
    }

    // Merge: A's start and incoming cache, B's end and outgoing cache
    aggregated_publics[START] <== a_publics[START];
    aggregated_publics[END] <== b_publics[END];
    for (var i = 0; i < HASH; i++) {
        aggregated_publics[REQUEST + i] <== a_publics[REQUEST + i];
        aggregated_publics[INCOMING + i] <== a_publics[INCOMING + i];
        aggregated_publics[OUTGOING + i] <== b_publics[OUTGOING + i];
    }
}
