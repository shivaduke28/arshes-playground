// Block Drop (bake): a falling-block puzzle whose blocks carry photos of the camera, so playing builds a collage.
//
// Pieces fall as windows on the live image. Where one lands, its window freezes into a photo.
//
// Controls along the bottom. Left hand, a direction pad: up = drop to the bottom, down = soft drop (while held),
// left / right = move (repeats while held). Right hand: rotate counterclockwise / clockwise.
// Tap the HOLD box to set the falling piece aside, or swap it with the one there, once per piece.
// Tap anywhere after game over to restart (taps in the first RESTART_DELAY seconds are ignored).

uniform float time;
uniform float deltaTime;
uniform int frame;
uniform float2 resolution;
uniform Texture2D<float3> cameraTex;
uniform SamplerState samp;
uniform float3 touch;

// How far block colors are pulled to their piece's hue. 0 = camera colors as they are.
[range(0.0, 1.0, 0.0)]
uniform float tint;
// Strength of the lines around blocks.
[range(0.0, 1.0, 0.6)]
uniform float outline;

static const int W = 10;
static const int H = 20;
// Rows above the board where pieces appear. Drawn, but nothing can lock there.
static const int SPAWN_ROWS = 2;
// The board fits above BTN_TOP (uv).
static const float BTN_TOP = 0.745;
static const int BTN_LEFT = 0;
static const int BTN_SOFT = 1;
static const int BTN_RIGHT = 2;
static const int BTN_DROP = 3;
static const int BTN_CCW = 4;
static const int BTN_CW = 5;
static const int BTN_HOLD = 6;
// Hold box: top-left in board cells, side in cells. It is both the display and the button.
// Its bottom edge lines up with the board's frame, whose line (HAIR wide) runs just outside the last row.
static const float HOLD_SIZE = 4.0;
static const float2 HOLD_POS = float2(11.0, float(H) + HAIR - HOLD_SIZE);
// Direction pad: center in uv, half extent as a fraction of resolution.y.
static const float2 PAD_CENTER = float2(0.19, 0.865);
static const float PAD_SIZE = 0.115;
// Rotate buttons: centers in uv, radius as a fraction of resolution.y.
static const float2 CCW_CENTER = float2(0.62, 0.865);
static const float2 CW_CENTER = float2(0.84, 0.865);
static const float ROT_RADIUS = 0.07;
// Icons are sized in this unit (a fraction of resolution.y), so every control shows them at the same size.
static const float ICON_UNIT = 0.09;
static const float REPEAT_DELAY = 0.25;
static const float REPEAT_INTERVAL = 0.06;
static const float SOFT_DROP_INTERVAL = 0.04;
// Taps are ignored this long after game over, so a press meant for the last piece doesn't restart at once.
static const float RESTART_DELAY = 1.0;

struct Game {
    int initialized;
    int piece;
    int rot;
    int px;
    int py;
    int next;
    int ghostY;
    int score;
    int lines;
    int gameOver;
    float overAge; // seconds since the game ended
    uint seed;
    float fallTimer;
    float prevTouch;
    int prevButton; // button index + 1, 0 = none
    float holdTime;
    float repeatTimer;
    float flash;
    float shake;   // random shake amplitude, in cells
    float kick;    // downward push from a hard drop, in cells
    uint fxSeed;
    int shardHead; // next slot in shards
    int sparkHead; // next slot in sparks
    // Last hard drop, for its trail and impact line.
    float dropAge;  // seconds since it
    int dropPiece;
    int dropPx;
    int dropFromY;
    int dropToY;
    int4 dropTop;   // per column of the piece's 4x4 box: its top row, -1 if empty
    int3 dropFloor; // landed piece's bottom edge: x0, x1 (cells, exclusive), y
    // ghostY is searched again only when this is set: falling doesn't change where the piece lands.
    int ghostDirty;
    int4 slots; // photo slots of the piece that landed last, in reading order of its cells
    int held;   // piece set aside: k + 1, 0 = none
    int holdUsed; // 1 until the next piece spawns
};

// Direction from the pad center decides the key, so gaps between keys still hit the nearer one. The pad's
// hit area is a square half again as wide as the drawn pad, because touches easily land just outside it.
// -1 when not touching, near the pad center, or outside every control.
static const float PAD_HIT = 1.5;
int buttonAt(float3 t) {
    if (t.z < 0.5) return -1;
    float2 p = t.xy * resolution;
    float2 d = (p - PAD_CENTER * resolution) / (PAD_SIZE * resolution.y);
    if (max(abs(d.x), abs(d.y)) <= PAD_HIT) {
        if (length(d) < 0.12) return -1;
        if (abs(d.x) > abs(d.y)) return d.x < 0.0 ? BTN_LEFT : BTN_RIGHT;
        return d.y < 0.0 ? BTN_DROP : BTN_SOFT;
    }
    float hit = ROT_RADIUS * resolution.y * 1.15;
    if (length(p - CCW_CENTER * resolution) <= hit) return BTN_CCW;
    if (length(p - CW_CENTER * resolution) <= hit) return BTN_CW;
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    float2 h = (p - origin) / cell - HOLD_POS;
    if (all(h >= -0.5) && all(h <= HOLD_SIZE + 0.5)) return BTN_HOLD;
    return -1;
}

[size(1)]
RWStructuredBuffer<Game> game;

// 0 = empty. Otherwise the low byte is k + 1 for a locked block of piece k, then its photo slot in bits 8..15.
[size(200)]
RWStructuredBuffer<int> board;

// Photos of block cells: 16 x 16 slots of TILE x TILE texels, untinted. Rows move by moving slot numbers.
static const int TILE = 64;
static const int ATLAS_SLOTS = 16;
[size2d(1024, 1024)]
RWTexture2D<float4> atlasRW;
Texture2D<float4> atlas;

// Photos to take this frame, one per cell of a piece that landed.
struct Capture {
    float2 srcPos; // top-left on screen, in pixels
    float srcSize; // side, in pixels
    int slot;      // -1 = unused
};
static const int CAPTURE_COUNT = 4;
[size(4)]
RWStructuredBuffer<Capture> captures;

// Photo color at f (0..1 across the cell) of a block with board value v.
float3 photoColor(int v, float2 f) {
    int slot = (v >> 8) & 0xFF;
    float inset = 0.5 / float(TILE);
    float2 tile = float2(slot % ATLAS_SLOTS, slot / ATLAS_SLOTS);
    return atlas.SampleLevel(samp, (tile + clamp(f, inset, 1.0 - inset)) / float(ATLAS_SLOTS), 0.0).rgb;
}

// Photo slot of the landed piece's cell at row r, column c of its box: counts the filled cells before it.
int pieceSlot(Game g, int r, int c) {
    int index = 0;
    for (int i = 0; i < r * 4 + c; i++) {
        if (shapeCell(g.piece, g.rot, i / 4, i % 4)) index++;
    }
    return g.slots[min(index, 3)];
}

// Pieces of cleared cells flying away as flat-colored pixels of their photo.
struct Shard {
    float2 pos;   // center, in cells
    float2 vel;   // cells per second
    float3 color; // tinted photo color where it broke off
    float size;   // side, in cells
    float life;   // seconds left; <= 0 is unused
};
static const int SHARD_COUNT = 512;
static const float SHARD_SIZE = 1.0 / 8.0; // cells
static const float SPARK_SIZE = 1.0 / 6.0; // cells
[size(512)]
RWStructuredBuffer<Shard> shards;

// Small glowing dots from line clears and hard drops.
struct Spark {
    float2 pos; // cells
    float2 vel; // cells per second
    float life; // seconds left; <= 0 is unused
    float maxLife;
    int piece;    // -1 = white
};
static const int SPARK_COUNT = 256;
[size(256)]
RWStructuredBuffer<Spark> sparks;

float rand01(inout uint s) {
    s = s * 1664525u + 1013904223u;
    return float(s >> 8) / 16777216.0;
}

// Board placement on screen, in pixels: the spawn rows, the board and side panel fit above the controls.
void boardLayout(out float cell, out float2 origin) {
    float top = resolution.y * 0.015;
    float areaH = resolution.y * (BTN_TOP - 0.02) - top;
    cell = min(areaH / float(H + SPAWN_ROWS), resolution.x / 16.0);
    origin = float2((resolution.x - 15.0 * cell) * 0.5, top + (areaH + float(SPAWN_ROWS - H) * cell) * 0.5);
}

// Screen shake, in cells.
float2 shakeOffset(Game g) {
    float2 wobble = float2(sin(time * 53.0), sin(time * 61.0 + 1.3));
    return wobble * g.shake + float2(0.0, g.kick);
}

void addShard(inout Game g, float2 pos, float2 vel, float size, float3 color) {
    Shard s;
    s.pos = pos;
    s.vel = vel;
    s.color = color;
    s.size = size;
    s.life = 0.6 + rand01(g.fxSeed) * 0.4;
    shards[g.shardHead] = s;
    g.shardHead = (g.shardHead + 1) % SHARD_COUNT;
}

void addSpark(inout Game g, float2 pos, float2 vel, float life, int piece) {
    Spark s;
    s.pos = pos;
    s.vel = vel;
    s.life = life;
    s.maxLife = life;
    s.piece = piece;
    sparks[g.sparkHead] = s;
    g.sparkHead = (g.sparkHead + 1) % SPARK_COUNT;
}

// Throws 3 small shards from random spots of every cell of row r, and a spark, before the row is removed.
void shatterRow(inout Game g, int r) {
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    for (int c = 0; c < W; c++) {
        int v = board[r * W + c];
        int piece = (v & 0xFF) - 1;
        // A piece that landed this frame has no photo yet: its color is still the live image.
        bool live = any(g.slots == ((v >> 8) & 0xFF));
        for (int k = 0; k < 3; k++) {
            float2 pos = float2(float(c) + rand01(g.fxSeed), float(r) + rand01(g.fxSeed));
            float2 vel = float2((pos.x - float(W) * 0.5) * 0.4 + (rand01(g.fxSeed) - 0.5) * 4.0,
                                -0.5 - rand01(g.fxSeed) * 2.0);
            float3 color = live
                ? cameraTex.SampleLevel(samp, (origin + pos * cell) / resolution, 0.0)
                : photoColor(v, saturate(pos - float2(c, r)));
            addShard(g, pos, vel, SHARD_SIZE, blockColor(color, piece));
        }
        for (int k = 0; k < 1; k++) {
            float a = 0.2 + rand01(g.fxSeed) * 2.74; // 0.2..2.94 rad: sideways to downward
            float speed = 6.0 + rand01(g.fxSeed) * 10.0;
            addSpark(g, float2(float(c) + 0.5, float(r) + 0.5), float2(cos(a), sin(a)) * speed,
                     0.4 + rand01(g.fxSeed) * 0.5, k == 0 ? piece : -1);
        }
    }
}

// Pixel sparks kicked up sideways from the bottom of the falling piece where it landed.
void landingSparks(inout Game g) {
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            if (!shapeCell(g.piece, g.rot, r, c)) continue;
            if (r < 3 && shapeCell(g.piece, g.rot, r + 1, c)) continue;
            float2 bottom = float2(float(g.px + c) + 0.5, float(g.py + r) + 1.0);
            for (int k = 0; k < 4; k++) {
                float side = (k & 1) == 0 ? -1.0 : 1.0;
                float2 vel = float2(side * (3.0 + rand01(g.fxSeed) * 7.0), -3.0 - rand01(g.fxSeed) * 6.0);
                addSpark(g, bottom + float2((rand01(g.fxSeed) - 0.5) * 0.9, -0.1), vel,
                         0.3 + rand01(g.fxSeed) * 0.35, k < 2 ? g.piece : -1);
            }
        }
    }
}

// 4x4 masks, 4 rotations per piece. Bit 15 is row 0 col 0, bit 0 is row 3 col 3.
static const uint SHAPES[28] = {
    0x0F00, 0x2222, 0x00F0, 0x4444, // I
    0x6600, 0x6600, 0x6600, 0x6600, // O
    0x4E00, 0x4640, 0x0E40, 0x4C40, // T
    0x6C00, 0x4620, 0x06C0, 0x8C40, // S
    0xC600, 0x2640, 0x0C60, 0x4C80, // Z
    0x8E00, 0x6440, 0x0E20, 0x44C0, // J
    0x2E00, 0x4460, 0x0E80, 0xC440, // L
};

// Cells outside the 4x4 box are empty. The shift stays in 0..15 for any r and c: callers pass out-of-box
// rows and columns behind && guards, and a shift of 32 or more is undefined in Metal, which some GPU
// compilers turn into garbage for the whole condition once they flatten the guards.
bool shapeCell(int piece, int rot, int r, int c) {
    uint m = SHAPES[piece * 4 + rot];
    uint bit = uint(15 - (r * 4 + c)) & 15u;
    bool inBox = uint(r) < 4u && uint(c) < 4u;
    return inBox && ((m >> bit) & 1u) != 0u;
}

// ---------------------------------------------------------------- game logic

bool fits(int piece, int rot, int x, int y) {
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            if (!shapeCell(piece, rot, r, c)) continue;
            int bx = x + c;
            int by = y + r;
            if (bx < 0 || bx >= W || by >= H) return false;
            if (by >= 0 && board[by * W + bx] != 0) return false;
        }
    }
    return true;
}

int randomPiece(inout uint seed) {
    seed = seed * 1664525u + 1013904223u;
    return int((seed >> 16) % 7u);
}

// Picks 4 photo slots no locked block uses. At most 200 of the 256 are in use.
int4 freeSlots() {
    uint used[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    for (int i = 0; i < W * H; i++) {
        int v = board[i];
        if (v == 0) continue;
        int slot = (v >> 8) & 0xFF;
        used[slot >> 5] |= 1u << uint(slot & 31);
    }
    int4 found = int4(0, 0, 0, 0);
    int n = 0;
    for (int slot = 0; slot < 256 && n < 4; slot++) {
        if ((used[slot >> 5] & (1u << uint(slot & 31))) != 0u) continue;
        found[n] = slot;
        n++;
    }
    return found;
}

// Puts the falling piece at its start.
void placeAtStart(inout Game g) {
    g.rot = 0;
    g.px = 3;
    // Starts in the spawn rows. The game ends when a piece locks above the top (see lockPiece).
    g.py = -SPAWN_ROWS;
    g.fallTimer = 0.0;
    g.ghostDirty = 1;
}

void spawn(inout Game g) {
    g.piece = g.next;
    g.next = randomPiece(g.seed);
    placeAtStart(g);
    g.holdUsed = 0;
}

// Sets the falling piece aside. The piece held before it, or else the next one, takes its place.
void holdPiece(inout Game g) {
    if (g.holdUsed != 0) return;
    int held = g.held;
    g.held = g.piece + 1;
    if (held == 0) {
        spawn(g);
    } else {
        g.piece = held - 1;
        placeAtStart(g);
    }
    g.holdUsed = 1;
}

// Board value of the landed piece's cell at row r, column c of its box.
int lockedCell(Game g, int r, int c) {
    return (g.piece + 1) | (pieceSlot(g, r, c) << 8);
}

void lockPiece(inout Game g) {
    g.slots = freeSlots();
    bool aboveTop = false;
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    int n = 0;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            if (!shapeCell(g.piece, g.rot, r, c)) continue;
            int by = g.py + r;
            // Cells above the top aren't on the board: bakeCell keeps showing them from the piece itself.
            if (by < 0) aboveTop = true;
            else board[by * W + g.px + c] = lockedCell(g, r, c);
            Capture cap;
            cap.srcPos = origin + float2(g.px + c, by) * cell;
            cap.srcSize = cell;
            cap.slot = g.slots[n];
            captures[n] = cap;
            n++;
        }
    }

    // Compact non-full rows downward.
    int write = H - 1;
    int cleared = 0;
    for (int r = H - 1; r >= 0; r--) {
        bool full = true;
        for (int c = 0; c < W; c++) {
            if (board[r * W + c] == 0) full = false;
        }
        if (full) {
            shatterRow(g, r);
            cleared++;
        } else {
            if (write != r) {
                for (int c = 0; c < W; c++) board[write * W + c] = board[r * W + c];
            }
            write--;
        }
    }
    for (int r = write; r >= 0; r--) {
        for (int c = 0; c < W; c++) board[r * W + c] = 0;
    }

    g.lines += cleared;
    g.score += cleared * cleared * 100;
    if (cleared > 0) {
        g.flash = 1.0;
        g.shake = max(g.shake, 0.15 + 0.1 * float(cleared));
    }

    if (aboveTop) g.gameOver = 1;
    else spawn(g);
}

void resetGame(inout Game g) {
    for (int i = 0; i < W * H; i++) board[i] = 0;
    g.score = 0;
    g.lines = 0;
    g.gameOver = 0;
    g.overAge = 0.0;
    g.held = 0;
    g.next = randomPiece(g.seed);
    spawn(g);
}

[dispatch(1, 1, 1)]
[numthreads(1, 1, 1)]
[shader("compute")]
void updateGame(uint3 id : SV_DispatchThreadID) {
    for (int i = 0; i < CAPTURE_COUNT; i++) captures[i].slot = -1;
    Game g = game[0];
    bool tapped = touch.z > 0.5 && g.prevTouch < 0.5;
    int btn = buttonAt(touch);
    int prevBtn = g.prevButton - 1;
    bool pressed = btn >= 0 && btn != prevBtn;
    bool held = btn >= 0 && btn == prevBtn;
    g.holdTime = held ? g.holdTime + deltaTime : 0.0;
    g.prevTouch = touch.z;
    g.prevButton = btn + 1;
    g.flash = max(0.0, g.flash - deltaTime * 3.0);
    g.shake *= exp(-deltaTime * 8.0);
    g.kick *= exp(-deltaTime * 14.0);
    g.dropAge += deltaTime;
    if (tapped) g.seed ^= uint(touch.x * 65535.0) * 31u + uint(frame);

    if (g.initialized == 0) {
        g.seed = 12345u + uint(frame) * 7919u;
        g.fxSeed = g.seed ^ 0x9E3779B9u;
        g.dropAge = 10.0;
        g.initialized = 1;
        resetGame(g);
    } else if (g.gameOver != 0) {
        g.overAge += deltaTime;
        if (tapped && g.overAge >= RESTART_DELAY) resetGame(g);
    } else {
        bool locked = false;

        if (btn == BTN_LEFT || btn == BTN_RIGHT) {
            bool move = pressed;
            if (pressed) {
                g.repeatTimer = 0.0;
            } else if (g.holdTime > REPEAT_DELAY) {
                g.repeatTimer += deltaTime;
                if (g.repeatTimer >= REPEAT_INTERVAL) {
                    g.repeatTimer = 0.0;
                    move = true;
                }
            }
            int dx = btn == BTN_LEFT ? -1 : 1;
            if (move && fits(g.piece, g.rot, g.px + dx, g.py)) {
                g.px += dx;
                g.ghostDirty = 1;
            }
        } else if (pressed && (btn == BTN_CW || btn == BTN_CCW)) {
            int nr = (g.rot + (btn == BTN_CW ? 1 : 3)) % 4;
            const int kicks[5] = { 0, -1, 1, -2, 2 };
            for (int k = 0; k < 5; k++) {
                if (fits(g.piece, nr, g.px + kicks[k], g.py)) {
                    g.rot = nr;
                    g.px += kicks[k];
                    g.ghostDirty = 1;
                    break;
                }
            }
        } else if (pressed && btn == BTN_HOLD) {
            holdPiece(g);
        } else if (pressed && btn == BTN_DROP) {
            g.dropFromY = g.py;
            for (int i = 0; i < H && fits(g.piece, g.rot, g.px, g.py + 1); i++) g.py++;
            g.dropToY = g.py;
            g.dropPiece = g.piece;
            g.dropPx = g.px;
            g.dropTop = int4(-1, -1, -1, -1);
            int minC = 4;
            int maxC = -1;
            int bottom = 0;
            for (int r = 3; r >= 0; r--) {
                for (int c = 0; c < 4; c++) {
                    if (!shapeCell(g.piece, g.rot, r, c)) continue;
                    g.dropTop[c] = r;
                    minC = min(minC, c);
                    maxC = max(maxC, c);
                    bottom = max(bottom, r + 1);
                }
            }
            g.dropFloor = int3(g.px + minC, g.px + maxC + 1, g.py + bottom);
            g.dropAge = 0.0;
            g.kick = 0.25;
            landingSparks(g);
            lockPiece(g);
            locked = true;
        }

        if (!locked) {
            int level = g.lines / 10;
            float interval = max(0.08, 0.7 - float(level) * 0.06);
            if (btn == BTN_SOFT) interval = min(interval, SOFT_DROP_INTERVAL);
            g.fallTimer += deltaTime;
            if (g.fallTimer >= interval) {
                g.fallTimer = 0.0;
                if (fits(g.piece, g.rot, g.px, g.py + 1)) g.py++;
                else lockPiece(g);
            }
        }
    }

    if (g.ghostDirty != 0) {
        g.ghostY = g.py;
        for (int i = 0; i < H && fits(g.piece, g.rot, g.px, g.ghostY + 1); i++) g.ghostY++;
        g.ghostDirty = 0;
    }
    game[0] = g;
}

// Takes the photos updateGame asked for: one row of 8 x 8 groups per capture, 2 x 2 taps per texel.
[dispatch(32, 8, 1)]
[numthreads(8, 8, 1)]
[shader("compute")]
void takePhotos(uint3 id : SV_DispatchThreadID) {
    Capture cap = captures[int(id.x) / TILE];
    if (cap.slot < 0) return;
    int2 t = int2(int(id.x) % TILE, int(id.y));
    float3 sum = float3(0.0);
    for (int i = 0; i < 4; i++) {
        float2 f = (float2(t) + 0.25 + 0.5 * float2(i & 1, i >> 1)) / float(TILE);
        sum += cameraTex.SampleLevel(samp, (cap.srcPos + f * cap.srcSize) / resolution, 0.0);
    }
    int2 tile = int2(cap.slot % ATLAS_SLOTS, cap.slot / ATLAS_SLOTS);
    atlasRW[uint2(tile * TILE + t)] = float4(sum / 4.0, 1.0);
}

// i: 0..SHARD_COUNT - 1 is a shard, the rest a spark. Runs in updateFrame.
void stepParticle(int i) {
    float dt = deltaTime;
    if (i < SHARD_COUNT) {
        Shard s = shards[i];
        if (s.life <= 0.0) return;
        s.vel.y += 20.0 * dt;
        s.pos += s.vel * dt;
        s.life -= dt;
        shards[i] = s;
    } else {
        int k = i - SHARD_COUNT;
        Spark s = sparks[k];
        if (s.life <= 0.0) return;
        s.vel *= exp(-dt * 3.0);
        s.vel.y += 12.0 * dt;
        s.pos += s.vel * dt;
        s.life -= dt;
        sparks[k] = s;
    }
}

// Per-cell state for the fragment shader, so it doesn't test the piece's shape for every pixel:
// owner in the low byte (see cellOwner), its photo slot as in board, CELL_GHOST set where the falling piece
// would land.
static const int CELL_GHOST = 0x100000;
// Starts with the spawn rows, then the board.
static const int CELL_COUNT = W * (H + SPAWN_ROWS);
[size(220)]
RWStructuredBuffer<int> cells;

int cellIndex(int2 c) {
    return (c.y + SPAWN_ROWS) * W + c.x;
}

// Runs in updateFrame.
void bakeCell(int i) {
    Game g = game[0];
    int x = i % W;
    int y = i / W - SPAWN_ROWS;
    int lc = x - g.px;
    bool live = g.gameOver == 0 && lc >= 0 && lc < 4;
    int ar = y - g.py;
    int gr = y - g.ghostY;
    int v = y >= 0 ? board[y * W + x] : 0;
    if (live && ar >= 0 && ar < 4 && shapeCell(g.piece, g.rot, ar, lc)) v = 100;
    // The piece that ended the game: the part that stuck out above the top.
    if (g.gameOver != 0 && y < 0 && lc >= 0 && lc < 4 && ar >= 0 && ar < 4 && shapeCell(g.piece, g.rot, ar, lc)) {
        v = lockedCell(g, ar, lc);
    }
    if (live && gr >= 0 && gr < 4 && shapeCell(g.piece, g.rot, gr, lc)) v |= CELL_GHOST;
    cells[i] = v;
}

// ---------------------------------------------------------------- drawing

// Pulls the hue of c toward the piece's hue, keeping brightness. Each of the 7 pieces owns a hue, evenly
// spaced around the color wheel. Saturation is raised to at least SAT_FLOOR, so white and grey turn pastel.
static const float HUE_PULL = 0.85;
static const float SAT_FLOOR = 0.35;
float3 pullToPieceHue(float3 c, int piece) {
    float maxC = max(c.r, max(c.g, c.b));
    float minC = min(c.r, min(c.g, c.b));
    float chroma = maxC - minC;
    float hue; // 0..1
    if (chroma <= 0.0) hue = 0.0;
    else if (maxC == c.r) hue = frac((c.g - c.b) / chroma / 6.0 + 1.0);
    else if (maxC == c.g) hue = ((c.b - c.r) / chroma + 2.0) / 6.0;
    else hue = ((c.r - c.g) / chroma + 4.0) / 6.0;
    float sat = maxC > 0.0 ? chroma / maxC : 0.0;

    float target = float(piece) / 7.0;
    // Grey has no hue of its own, so it goes all the way to the target.
    float d = frac(target - hue + 0.5) - 0.5; // shortest way around the wheel
    // Hues near the opposite side would land on either side of the target depending on noise, so they go
    // all the way too.
    float pull = lerp(1.0, HUE_PULL, saturate(sat / 0.15) * (1.0 - smoothstep(0.3, 0.45, abs(d))));
    float h = frac(hue + d * pull);
    float s = lerp(SAT_FLOOR, 1.0, sat);
    float3 rgb = saturate(abs(frac(h + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
    return maxC * lerp(float3(1.0), rgb, s);
}

// Color of a block of `piece` over camera or photo color c.
float3 blockColor(float3 c, int piece) {
    return lerp(c, pullToPieceHue(c, piece), tint);
}

// The camera image blurred and grey, read in the fragment shader. Blurring is done once per frame on a
// 1/16 size copy (downsample, then a separable Gaussian), so the fragment shader samples it once per pixel.
static const int BLUR_W = RESOLUTION_X / 16;
static const int BLUR_H = RESOLUTION_Y / 16;

[size2d(BLUR_W, BLUR_H)]
RWTexture2D<float4> lumaSmallRW;
Texture2D<float4> lumaSmall;
[size2d(BLUR_W, BLUR_H)]
RWTexture2D<float4> lumaHRW;
Texture2D<float4> lumaH;
[size2d(BLUR_W, BLUR_H)]
RWTexture2D<float4> lumaBlurRW;
Texture2D<float4> lumaBlur;

// Grey average of the camera over each texel's footprint, from a 2x2 grid of bilinear taps (the Gaussian
// passes after this smooth out what that misses).
// Runs in updateFrame.
void downsampleTexel(uint2 id) {
    float2 texel = 1.0 / float2(BLUR_W, BLUR_H);
    float sum = 0.0;
    for (int y = 0; y < 2; y++) {
        for (int x = 0; x < 2; x++) {
            float2 uv = (float2(id) + (float2(x, y) + 0.5) / 2.0) * texel;
            sum += dot(cameraTex.SampleLevel(samp, uv, 0.0), float3(0.2126, 0.7152, 0.0722));
        }
    }
    lumaSmallRW[id] = float4(sum / 4.0, 0.0, 0.0, 1.0);
}

// Everything that only needs updateGame's result, in one dispatch: particles, the cell table, and the
// blur's downsample (which needs nothing). One thread per item, in that order.
static const int FRAME_ITEMS = SHARD_COUNT + SPARK_COUNT + CELL_COUNT + BLUR_W * BLUR_H;
[dispatch((FRAME_ITEMS + 63) / 64, 1, 1)]
[numthreads(64, 1, 1)]
[shader("compute")]
void updateFrame(uint3 id : SV_DispatchThreadID) {
    int i = int(id.x);
    if (i < SHARD_COUNT + SPARK_COUNT) {
        stepParticle(i);
        return;
    }
    i -= SHARD_COUNT + SPARK_COUNT;
    if (i < CELL_COUNT) {
        bakeCell(i);
        return;
    }
    i -= CELL_COUNT;
    if (i < BLUR_W * BLUR_H) downsampleTexel(uint2(i % BLUR_W, i / BLUR_W));
}

// Gaussian with sigma = 3 texels over +-6 texels, in 7 bilinear taps: each side tap sits between two
// texels where filtering mixes them in the ratio of their weights.
float gaussianTaps(Texture2D<float4> src, float2 uv, float2 step) {
    const float3 w = float3(1.7467, 1.0176, 0.3847);
    const float3 o = float3(1.4585, 3.4040, 5.3510);
    float sum = src.SampleLevel(samp, uv, 0.0).r;
    for (int i = 0; i < 3; i++) {
        sum += (src.SampleLevel(samp, uv + step * o[i], 0.0).r + src.SampleLevel(samp, uv - step * o[i], 0.0).r) * w[i];
    }
    return sum / 7.298;
}

[dispatch((BLUR_W + 7) / 8, (BLUR_H + 7) / 8, 1)]
[numthreads(8, 8, 1)]
[shader("compute")]
void blurHorizontal(uint3 id : SV_DispatchThreadID) {
    if (id.x >= uint(BLUR_W) || id.y >= uint(BLUR_H)) return;
    float2 texel = 1.0 / float2(BLUR_W, BLUR_H);
    float2 uv = (float2(id.xy) + 0.5) * texel;
    lumaHRW[id.xy] = float4(gaussianTaps(lumaSmall, uv, float2(texel.x, 0.0)), 0.0, 0.0, 1.0);
}

[dispatch((BLUR_W + 7) / 8, (BLUR_H + 7) / 8, 1)]
[numthreads(8, 8, 1)]
[shader("compute")]
void blurVertical(uint3 id : SV_DispatchThreadID) {
    if (id.x >= uint(BLUR_W) || id.y >= uint(BLUR_H)) return;
    float2 texel = 1.0 / float2(BLUR_W, BLUR_H);
    float2 uv = (float2(id.xy) + 0.5) * texel;
    lumaBlurRW[id.xy] = float4(gaussianTaps(lumaH, uv, float2(0.0, texel.y)), 0.0, 0.0, 1.0);
}

float blurredLuma(float2 uv) {
    return lumaBlur.Sample(samp, uv).r;
}

float sdSegment(float2 p, float2 a, float2 b) {
    float2 pa = p - a;
    float2 ba = b - a;
    return length(pa - ba * saturate(dot(pa, ba) / dot(ba, ba)));
}

// Seven-segment digit drawn as thin strokes with small gaps at the joints, like the board's lines.
// q: from the top-left of the digit, in the digit's box (DIGIT_W x DIGIT_H, in cells). Returns the distance
// to the nearest lit segment.
static const float DIGIT_W = 0.3;
static const float DIGIT_H = 0.5;
static const float DIGIT_PITCH = 0.45;
// Bits: a b c d e f g = 1 2 4 8 16 32 64 (top, top-right, bottom-right, bottom, bottom-left, top-left, middle).
static const int DIGIT_MASKS[10] = { 0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F };
// Segment ends, already shortened by the 0.04 gap at the joints: xy = start, zw = end.
static const float4 DIGIT_SEGMENTS[7] = {
    float4(0.04, 0.0, DIGIT_W - 0.04, 0.0),
    float4(DIGIT_W, 0.04, DIGIT_W, DIGIT_H * 0.5 - 0.04),
    float4(DIGIT_W, DIGIT_H * 0.5 + 0.04, DIGIT_W, DIGIT_H - 0.04),
    float4(0.04, DIGIT_H, DIGIT_W - 0.04, DIGIT_H),
    float4(0.0, DIGIT_H * 0.5 + 0.04, 0.0, DIGIT_H - 0.04),
    float4(0.0, 0.04, 0.0, DIGIT_H * 0.5 - 0.04),
    float4(0.04, DIGIT_H * 0.5, DIGIT_W - 0.04, DIGIT_H * 0.5),
};
float digitDistance(float2 q, int d) {
    int m = DIGIT_MASKS[d];
    float dist = 1e5;
    for (int s = 0; s < 7; s++) {
        if ((m & (1 << s)) == 0) continue;
        float4 seg = DIGIT_SEGMENTS[s];
        dist = min(dist, sdSegment(q, seg.xy, seg.zw));
    }
    return dist;
}

// Coverage of a zero-padded number of `digits` digits. q: in cells, from the
// top-left of the number. lineW: stroke width in cells; px: one pixel in cells.
float number(float2 q, int value, int digits, float lineW, float px) {
    if (q.y < -lineW || q.y > DIGIT_H + lineW || q.x < -lineW) return 0.0;
    int idx = int(floor((q.x + (DIGIT_PITCH - DIGIT_W) * 0.5) / DIGIT_PITCH));
    if (idx < 0 || idx >= digits) return 0.0;
    int div = 1;
    for (int i = 0; i < digits - 1 - idx; i++) div *= 10;
    float d = digitDistance(q - float2(float(idx) * DIGIT_PITCH, 0.0), (value / div) % 10);
    return saturate(0.5 - (d - lineW * 0.5) / px);
}

// iq's equilateral triangle SDF, tip toward +y.
float sdTriangle(float2 p, float r) {
    const float k = sqrt(3.0);
    p.x = abs(p.x) - r;
    p.y = p.y + r / k;
    if (p.x + k * p.y > 0.0) p = float2(p.x - k * p.y, -k * p.x - p.y) / 2.0;
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}

float sdBox(float2 p, float2 b) {
    float2 d = abs(p) - b;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

// q: button-local, origin at the center, y down, 1 unit = ICON_UNIT.
// Every icon fits a 0.4 x 0.4 box, and strokes are 0.06 thick.
// sdTriangle(p, r) spans 2r across and sqrt(3) * r along the tip, with its centroid at p = 0.
float iconDistance(int i, float2 q) {
    if (i == BTN_LEFT) return sdTriangle(float2(q.y, -q.x), 0.2);
    if (i == BTN_RIGHT) return sdTriangle(float2(q.y, q.x), 0.2);
    if (i == BTN_SOFT) return sdTriangle(float2(q.x, q.y), 0.2);
    if (i == BTN_DROP) {
        // Triangle top edge at y = -0.2, bar bottom edge at y = 0.2.
        float r = 0.17;
        float tri = sdTriangle(float2(q.x, q.y + 0.2 - r / sqrt(3.0)), r);
        float bar = sdBox(q - float2(0.0, 0.17), float2(0.2, 0.03));
        return min(tri, bar);
    }
    // Rotate: a 3/4 ring of outer radius 0.2, open at the top-right, with an arrowhead pointing right.
    // Counterclockwise is the mirror image.
    if (i == BTN_CCW) q.x = -q.x;
    float ring = abs(length(q) - 0.17) - 0.03;
    if (q.x > 0.0 && q.y < 0.0) ring = 1.0;
    float head = sdTriangle(float2(q.y + 0.17, q.x - 0.02), 0.08);
    return min(ring, head);
}

// One pad key pointing up, in pad units (y down, the pad spans -1..1): an arm with its inner end cut
// into a point toward the center, corners rounded.
float padKey(float2 p) {
    const float w = 0.34;
    const float gap = 0.05;
    const float r = 0.1;
    float box = sdBox(p - float2(0.0, -0.5), float2(w - r, 0.5 - r));
    float wedge = (p.y + abs(p.x)) * 0.70710678 + gap + r;
    return length(max(float2(box, wedge), 0.0)) + min(max(box, wedge), 0.0) - r;
}

// UI parts, each drawn as its own quad (see uiVertex).
// UI_PAD + BTN_* is one pad key.
static const int UI_PAD = 0;
static const int UI_CCW = 4;
static const int UI_CW = 5;
static const int UI_NEXT = 6;
static const int UI_SCORE = 7;
static const int UI_LINES = 8;
static const int UI_BANNER = 9;
static const int UI_HOLD = 10;
static const int UI_COUNT = 11;

// 5x5 pixel font, just the letters the texts below need. Rows top to bottom, 5 bits each, the
// leftmost pixel in the high bit of its row: bit 24 is the top-left pixel.
#define GLYPH(a, b, c, d, e) ((uint(a) << 20) | (uint(b) << 15) | (uint(c) << 10) | (uint(d) << 5) | uint(e))
static const uint GLYPHS[14] = {
    0u,                              // space
    GLYPH(14, 17, 31, 17, 17),       // A
    GLYPH(31, 16, 30, 16, 31),       // E
    GLYPH(15, 16, 23, 17, 15),       // G
    GLYPH(17, 27, 21, 17, 17),       // M
    GLYPH(14, 17, 17, 17, 14),       // O
    GLYPH(30, 17, 30, 16, 16),       // P
    GLYPH(30, 17, 30, 18, 17),       // R
    GLYPH(15, 16, 14, 1, 30),        // S
    GLYPH(31, 4, 4, 4, 4),           // T
    GLYPH(17, 17, 17, 10, 4),        // V
    GLYPH(17, 17, 31, 17, 17),       // H
    GLYPH(16, 16, 16, 16, 31),       // L
    GLYPH(30, 17, 17, 17, 30),       // D
};
// Texts as GLYPHS indices.
static const int GAME_OVER_TEXT[9] = { 3, 1, 4, 2, 0, 5, 10, 2, 7 };
static const int TAP_TEXT[12] = { 9, 1, 6, 0, 9, 5, 0, 8, 9, 1, 7, 9 };
static const int HOLD_TEXT[4] = { 11, 5, 12, 13 };
static const int GAME_OVER_LEN = 9;
static const int TAP_LEN = 12;
static const int HOLD_LEN = 4;
// A glyph is 5 font pixels wide, plus 1 between glyphs.
static const float GLYPH_PITCH = 6.0;

// Banner over the board while the game is over, in cells: a dark band, "GAME OVER", and once a tap can
// restart, a blinking "TAP TO START".
static const float BANNER_TOP = 7.5;
static const float BANNER_BOTTOM = 11.2;
static const float TITLE_PIXEL = 0.15; // font pixel, in cells
static const float TITLE_Y = 8.2;
static const float PROMPT_PIXEL = 0.1;
static const float PROMPT_Y = 9.9;

// Coverage of text `line` (0: GAME OVER, 1: TAP TO START, 2: HOLD). q: from the top-left of the line, in font
// pixels; px: one screen pixel in font pixels. Each font pixel is a small square with a gap around it, like
// the blocks.
float textCoverage(float2 q, int line, float px) {
    int len = line == 0 ? GAME_OVER_LEN : (line == 1 ? TAP_LEN : HOLD_LEN);
    if (q.x < 0.0 || q.y < 0.0 || q.y >= 5.0 || q.x >= float(len) * GLYPH_PITCH) return 0.0;
    int i = int(q.x / GLYPH_PITCH);
    int2 cp = int2(floor(q)) - int2(i * int(GLYPH_PITCH), 0);
    if (cp.x < 0 || cp.x >= 5 || cp.y < 0 || cp.y >= 5) return 0.0;
    int letter = 0;
    if (line == 0) letter = GAME_OVER_TEXT[i];
    else if (line == 1) letter = TAP_TEXT[i];
    else letter = HOLD_TEXT[i];
    uint glyph = GLYPHS[letter];
    if (((glyph >> uint(24 - (cp.y * 5 + cp.x))) & 1u) == 0u) return 0.0;
    float sd = sdBox(frac(q) - 0.5, float2(0.42));
    return saturate(0.5 - sd / px);
}

// Draws the banner over acc. bp: position in cells; cell: cell size in pixels.
float4 drawBanner(float4 acc, Game g, float2 bp, float cell) {
    if (bp.y < BANNER_TOP - HAIR || bp.y > BANNER_BOTTOM + HAIR || bp.x < 0.0 || bp.x > float(W)) return acc;
    acc = over(acc, float3(0.0), 0.75);
    if (abs(bp.y - BANNER_TOP) < HAIR || abs(bp.y - BANNER_BOTTOM) < HAIR) acc = over(acc, float3(1.0), 0.85);

    float titleW = (float(GAME_OVER_LEN) * GLYPH_PITCH - 1.0) * TITLE_PIXEL;
    float2 titleOrigin = float2((float(W) - titleW) * 0.5, TITLE_Y);
    float title = textCoverage((bp - titleOrigin) / TITLE_PIXEL, 0, 1.0 / (cell * TITLE_PIXEL));
    acc = over(acc, float3(1.0), title * 0.9);

    if (g.overAge >= RESTART_DELAY && frac((g.overAge - RESTART_DELAY) * 1.2) < 0.7) {
        float promptW = (float(TAP_LEN) * GLYPH_PITCH - 1.0) * PROMPT_PIXEL;
        float2 promptOrigin = float2((float(W) - promptW) * 0.5, PROMPT_Y);
        float prompt = textCoverage((bp - promptOrigin) / PROMPT_PIXEL, 1, 1.0 / (cell * PROMPT_PIXEL));
        acc = over(acc, float3(1.0), prompt * 0.85);
    }
    return acc;
}

// Styled like the board: an empty control shows the camera image blurred, grey and dark like an empty
// cell, a pressed one shows it sharp and pulled to the falling piece's hue like a block. A white line of
// width lineW runs along the inside of the edge. sd, px and lineW share units.
float4 over(float4 acc, float3 c, float k) {
    return float4(acc.rgb * (1.0 - k) + c * k, acc.a * (1.0 - k) + k);
}

float4 drawControl(float4 acc, float sd, float px, float lineW, bool active, float2 uv, int piece) {
    float fill = saturate(0.5 - sd / px);
    if (fill > 0.0) {
        float3 inside = active
            ? blockColor(cameraTex.Sample(samp, uv), piece)
            : float3(blurredLuma(uv) * 0.12);
        acc = over(acc, inside, fill);
    }
    float edge = saturate(0.5 - (abs(sd + lineW * 0.5) - lineW * 0.5) / px);
    return over(acc, float3(1.0), edge * 0.85);
}

// Draws UI part `kind` (UI_PAD, UI_CCW or UI_CW) over acc. lineW: outline width in pixels. piece: the
// falling piece, whose hue a pressed control shows.
// Pad key `key` rotated to point up: maps a pad-unit offset from the pad center into that key's frame.
float2 toKeyFrame(int key, float2 d) {
    if (key == BTN_LEFT) return float2(-d.y, d.x);
    if (key == BTN_RIGHT) return float2(d.y, -d.x);
    if (key == BTN_SOFT) return -d;
    return d;
}

float2 fromKeyFrame(int key, float2 k) {
    if (key == BTN_LEFT) return float2(k.y, -k.x);
    if (key == BTN_RIGHT) return float2(-k.y, k.x);
    if (key == BTN_SOFT) return -k;
    return k;
}

float4 drawButton(float4 acc, int kind, float2 uv, int activeBtn, float lineW, int piece) {
    float2 p = uv * resolution;
    float iconUnit = ICON_UNIT * resolution.y;

    if (kind < UI_CCW) {
        int key = kind - UI_PAD;
        float padUnit = PAD_SIZE * resolution.y;
        float2 k = toKeyFrame(key, (p - PAD_CENTER * resolution) / padUnit);
        float sd = padKey(k);
        if (sd * padUnit > 1.0) return acc;
        acc = drawControl(acc, sd, 1.0 / padUnit, lineW / padUnit, key == activeBtn, uv, piece);
        // Icon at the middle of the arm. Up shows the drop icon upright; the others show an arrow outward.
        float2 q = (k - float2(0.0, -0.58)) * padUnit / iconUnit;
        if (max(abs(q.x), abs(q.y)) > 0.25) return acc;
        float icon = key == BTN_DROP ? iconDistance(BTN_DROP, q) : sdTriangle(float2(q.x, -q.y), 0.17);
        float mask = saturate(0.5 - icon * iconUnit) * saturate(0.5 - sd * padUnit);
        return over(acc, float3(1.0), mask * 0.85);
    }

    int id = kind == UI_CCW ? BTN_CCW : BTN_CW;
    float2 c = (kind == UI_CCW ? CCW_CENTER : CW_CENTER) * resolution;
    float sd = (length(p - c) - ROT_RADIUS * resolution.y) / iconUnit;
    if (sd * iconUnit > 1.0) return acc;
    acc = drawControl(acc, sd, 1.0 / iconUnit, lineW / iconUnit, id == activeBtn, uv, piece);
    float2 q = (p - c) / iconUnit;
    if (max(abs(q.x), abs(q.y)) > 0.25) return acc;
    float mask = saturate(0.5 - iconDistance(id, q) * iconUnit) * saturate(0.5 - sd * iconUnit);
    return over(acc, float3(1.0), mask * 0.85);
}

// Whether nf (0..1 in cell nc of the piece's box, rotation 0) is within w of the piece's outer edge.
bool pieceEdge(int piece, int2 nc, float2 nf, float w) {
    if (nf.x < w && !shapeCell(piece, 0, nc.y, nc.x - 1)) return true;
    if (nf.x > 1.0 - w && !shapeCell(piece, 0, nc.y, nc.x + 1)) return true;
    if (nf.y < w && !shapeCell(piece, 0, nc.y - 1, nc.x)) return true;
    return nf.y > 1.0 - w && !shapeCell(piece, 0, nc.y + 1, nc.x);
}

// The HOLD label and box over acc. bp: position in cells; cell: cell size in pixels. Dimmed once used.
static const float HOLD_PIXEL = 0.08; // font pixel of the label, in cells
static const float HOLD_LABEL_Y = HOLD_POS.y - 0.7;
static const float HOLD_PIECE = 0.75; // size of the held piece's cells, in board cells
float4 drawHold(float4 acc, Game g, float2 bp, float2 uv, float cell, bool active) {
    float strength = g.holdUsed != 0 ? 0.35 : 1.0;
    float label = textCoverage((bp - float2(HOLD_POS.x, HOLD_LABEL_Y)) / HOLD_PIXEL, 2, 1.0 / (cell * HOLD_PIXEL));
    acc = over(acc, float3(1.0), label * 0.85 * strength);

    float2 q = bp - HOLD_POS - HOLD_SIZE * 0.5;
    const float r = 0.35;
    float sd = sdBox(q, float2(HOLD_SIZE * 0.5 - r)) - r;
    if (sd * cell > 1.0) return acc;
    acc = drawControl(acc, sd, 1.0 / cell, HAIR, active, uv, g.piece);
    if (g.held == 0) return acc;

    int piece = g.held - 1;
    // Middle of the piece within its box.
    float2 middle = piece == 0 ? float2(2.0, 1.5) : (piece == 1 ? float2(2.0, 1.0) : float2(1.5, 1.0));
    float2 np = q / HOLD_PIECE + middle;
    int2 nc = int2(floor(np));
    float2 nf = np - float2(nc);
    if (!shapeCell(piece, 0, nc.y, nc.x)) return acc;
    acc = over(acc, blockColor(cameraTex.SampleLevel(samp, uv, 0.0), piece), strength);
    if (pieceEdge(piece, nc, nf, HAIR / HOLD_PIECE)) acc = over(acc, float3(1.0), 0.85 * strength);
    return acc;
}

static const float GHOST_BRIGHTNESS = 0.6;
static const float TRAIL_TIME = 0.3;
static const float IMPACT_TIME = 0.35;

// Trail of the last hard drop over empty cell c: how strongly to show it (0..1). Each column of the piece
// leaves a band from where its top cell started to where it landed, densest at the landing end.
float dropTrail(Game g, float2 bp, int2 c) {
    if (g.dropAge >= TRAIL_TIME || g.dropToY <= g.dropFromY) return 0.0;
    int lc = c.x - g.dropPx;
    if (lc < 0 || lc >= 4) return 0.0;
    int top = g.dropTop[lc];
    if (top < 0) return 0.0;
    float y0 = float(g.dropFromY + top);
    float y1 = float(g.dropToY + top);
    if (bp.y < y0 || bp.y >= y1) return 0.0;
    float v = (bp.y - y0) / (y1 - y0);
    float fade = 1.0 - g.dropAge / TRAIL_TIME;
    return v * v * fade * fade;
}

// Impact line of the last hard drop: a white line along the bottom of the landed piece that stretches
// sideways and fades. Returns its coverage (0..1). w: line width in cells.
float dropImpact(Game g, float2 bp, float w) {
    if (g.dropAge >= IMPACT_TIME) return 0.0;
    float t = g.dropAge / IMPACT_TIME;
    float grow = (1.0 - (1.0 - t) * (1.0 - t)) * 3.0;
    if (bp.x < float(g.dropFloor.x) - grow || bp.x > float(g.dropFloor.y) + grow) return 0.0;
    if (abs(bp.y - float(g.dropFloor.z)) > w) return 0.0;
    return 1.0 - t;
}

// Who fills cell c, from cells (baked once per frame): 0 = nobody (or outside the board and spawn rows),
// k + 1 = locked block of piece k, 100 = the falling piece.
int cellOwner(int2 c) {
    if (c.x < 0 || c.x >= W || c.y < -SPAWN_ROWS || c.y >= H) return 0;
    return cells[cellIndex(c)] & 0xFF;
}

// Whether cell c is where the falling piece would land.
bool isGhost(int2 c) {
    if (c.x < 0 || c.x >= W || c.y < 0 || c.y >= H) return false;
    return (cells[cellIndex(c)] & CELL_GHOST) != 0;
}

// Hairline on the cell sides of f (0..1) facing a different owner: bright where the neighbour is empty,
// faint between pieces. w: line width in cells.
float contour(int2 c, float2 f, float w) {
    float2 k = min(f, 1.0 - f);
    if (min(k.x, k.y) >= w) return 0.0;
    int me = cellOwner(c);
    float line = 0.0;
    int2 side = int2(f.x < 0.5 ? -1 : 1, f.y < 0.5 ? -1 : 1);
    if (k.x < w) {
        int other = cellOwner(c + int2(side.x, 0));
        if (other != me) line = other == 0 ? 0.85 : 0.3;
    }
    if (k.y < w) {
        int other = cellOwner(c + int2(0, side.y));
        if (other != me) line = max(line, other == 0 ? 0.85 : 0.3);
    }
    return line;
}

[pass(0)]
[shader("fragment")]
float4 fragmentMain(float2 uv : TEXCOORD) : SV_Target {
    Game g = game[0];
    float2 p = uv * resolution;
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    origin += shakeOffset(g) * cell;
    float2 bp = (p - origin) / cell; // position in cells
    float2 cellUV = cell / resolution;
    // Line widths in cells, not pixels: the image is rendered larger than the screen shows it, so a
    // pixel-wide line disappears once scaled down.
    float hair = 0.025;
    float ghostLine = 0.035;

    float3 col = float3(0.0);

    // Board: the camera image shows sharp and in color only through the blocks; empty cells show it
    // blurred, grey and dark.
    // The spawn rows show only the falling piece.
    int2 c = int2(floor(bp));
    bool inBoard = bp.x >= 0.0 && bp.x < float(W) && bp.y >= 0.0 && bp.y < float(H);
    if (inBoard || (bp.y < 0.0 && cellOwner(c) != 0)) {
        float2 f = frac(bp);
        int owner = cellOwner(c);
        if (owner != 0) {
            float3 photo = owner == 100 ? cameraTex.SampleLevel(samp, uv, 0.0) : photoColor(cells[cellIndex(c)], f);
            col = blockColor(photo, owner == 100 ? g.piece : owner - 1);
        } else {
            col = float3(blurredLuma(uv) * 0.12);
            float2 k = min(f, 1.0 - f);
            // A dot at a grid corner only where no line passes: the four cells around it are open and the
            // corner is inside the board.
            if (length(k) < 0.035) {
                int2 corner = int2(round(bp));
                bool open = corner.x > 0 && corner.x < W && corner.y > 0 && corner.y < H;
                for (int n = 0; n < 4 && open; n++) {
                    int2 nc = corner - int2(n & 1, n >> 1);
                    open = cells[cellIndex(nc)] == 0;
                }
                if (open) col = lerp(col, float3(1.0), 0.2);
            }
            // Where the piece would land: the live image it would freeze, in grey and dimmer than a block.
            if (isGhost(c)) {
                col = float3(dot(cameraTex.SampleLevel(samp, uv, 0.0), float3(0.2126, 0.7152, 0.0722)) * GHOST_BRIGHTNESS);
                int2 side = int2(f.x < 0.5 ? -1 : 1, f.y < 0.5 ? -1 : 1);
                bool edge = (k.x < ghostLine && !isGhost(c + int2(side.x, 0)))
                         || (k.y < ghostLine && !isGhost(c + int2(0, side.y)));
                if (edge) col = lerp(col, float3(1.0), 0.6);
            }
        }
        if (owner == 0) {
            float trail = dropTrail(g, bp, c);
            if (trail > 0.0) {
                float3 trailColor = blockColor(cameraTex.SampleLevel(samp, uv, 0.0), g.dropPiece);
                col = lerp(col, trailColor, trail * 0.85);
            }
        }
        col = lerp(col, float3(1.0), contour(c, f, hair) * (cellOwner(c) == 100 ? 1.0 : outline));
        col = lerp(col, float3(1.0), dropImpact(g, bp, hair * 1.5) * 0.9);

        col += g.flash * 0.25;
    } else {
        float2 d = max(-bp, bp - float2(W, H));
        if (max(d.x, d.y) < hair) col = float3(0.85);
    }
    return float4(col, 1.0);
}

// ---------------------------------------------------------------- controls, next piece, score
// Drawn as quads over just their own areas, so the rest of the screen doesn't pay for them.

static const float2 QUAD[4] = { float2(-0.5, -0.5), float2(0.5, -0.5), float2(-0.5, 0.5), float2(0.5, 0.5) };

// Pixel position to clip space (uv has y down).
float4 toClip(float2 p) {
    float2 uv = p / resolution;
    return float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

static const float HAIR = 0.025; // line width in cells, same as the board's

// kind, activeBtn, piece, cell: the same at every vertex of a quad.
struct UIVertex {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    float4 info : TEXCOORD1; // x: UI_*, y: pressed button (buttonAt), z: falling piece, w: cell size in pixels
};

// Pixel area of UI part `kind`, with room for its antialiased edge.
void uiRect(int kind, Game g, out float2 lo, out float2 hi) {
    float iconUnit = ICON_UNIT * resolution.y;
    if (kind < UI_CCW) {
        // The up key spans x -0.34..0.34 and y -1..0 in pad units (see padKey); the others are it rotated.
        float padUnit = PAD_SIZE * resolution.y;
        float2 a = fromKeyFrame(kind - UI_PAD, float2(-0.36, -1.02));
        float2 b = fromKeyFrame(kind - UI_PAD, float2(0.36, 0.0));
        float2 c = PAD_CENTER * resolution;
        lo = c + min(a, b) * padUnit - 2.0;
        hi = c + max(a, b) * padUnit + 2.0;
        return;
    }
    if (kind == UI_CCW || kind == UI_CW) {
        float2 c = (kind == UI_CCW ? CCW_CENTER : CW_CENTER) * resolution;
        float h = ROT_RADIUS * resolution.y + 0.05 * iconUnit + 2.0;
        lo = c - h;
        hi = c + h;
        return;
    }
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    origin += shakeOffset(g) * cell;
    float2 a;
    float2 b;
    if (kind == UI_BANNER) {
        if (g.gameOver == 0) {
            lo = float2(0.0);
            hi = float2(0.0);
            return;
        }
        a = float2(0.0, BANNER_TOP);
        b = float2(float(W), BANNER_BOTTOM);
    } else if (kind == UI_HOLD) {
        a = float2(HOLD_POS.x, HOLD_LABEL_Y);
        b = HOLD_POS + HOLD_SIZE;
    } else if (kind == UI_NEXT) {
        a = float2(11.0, 1.0);
        b = float2(15.0, 5.0);
    } else {
        float digits = kind == UI_SCORE ? 6.0 : 3.0;
        a = float2(11.0, kind == UI_SCORE ? 6.5 : 7.5) - 0.1;
        b = a + float2(digits * DIGIT_PITCH + 0.2, DIGIT_H + 0.2);
    }
    lo = origin + a * cell - 2.0;
    hi = origin + b * cell + 2.0;
}

[pass(1)]
[primitive(4, UI_COUNT)]
[shader("vertex")]
UIVertex uiVertex(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Game g = game[0];
    float2 lo;
    float2 hi;
    uiRect(int(iid), g, lo, hi);
    float2 p = lerp(lo, hi, QUAD[vid] + 0.5);
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    UIVertex o;
    o.position = toClip(p);
    o.uv = p / resolution;
    o.info = float4(float(iid), float(buttonAt(touch)), float(g.piece), cell);
    return o;
}

[pass(1)]
[blend(BlendMode.Alpha)]
[shader("fragment")]
float4 uiFragment(UIVertex input) : SV_Target {
    int kind = int(round(input.info.x));
    float2 uv = input.uv;
    float cell = input.info.w;
    float4 acc = float4(0.0);

    if (kind <= UI_CW) {
        acc = drawButton(acc, kind, uv, int(round(input.info.y)), HAIR * cell, int(round(input.info.z)));
    } else {
        Game g = game[0];
        float cellUnused;
        float2 origin;
        boardLayout(cellUnused, origin);
        origin += shakeOffset(g) * cell;
        float2 bp = (uv * resolution - origin) / cell;
        if (kind == UI_BANNER) {
            acc = drawBanner(acc, g, bp, cell);
        } else if (kind == UI_HOLD) {
            acc = drawHold(acc, g, bp, uv, cell, int(round(input.info.y)) == BTN_HOLD);
        } else if (kind == UI_NEXT) {
            // The camera image through the next piece's shape.
            float2 np = bp - float2(11.0, 1.0);
            int2 nc = int2(floor(np));
            float2 nf = np - float2(nc);
            if (all(nc >= 0) && all(nc < 4) && shapeCell(g.next, 0, nc.y, nc.x)) {
                acc = over(acc, blockColor(cameraTex.Sample(samp, uv), g.next), 1.0);
                if (pieceEdge(g.next, nc, nf, HAIR)) acc = over(acc, float3(1.0), 0.85);
            }
        } else {
            // Score (6 digits) and cleared lines (3 digits), half a cell tall.
            float v = kind == UI_SCORE
                ? number(bp - float2(11.0, 6.5), g.score, 6, HAIR, 1.0 / cell)
                : number(bp - float2(11.0, 7.5), g.lines, 3, HAIR, 1.0 / cell);
            acc = over(acc, float3(1.0), v * 0.85);
        }
    }
    if (acc.a <= 0.0) discard;
    return float4(acc.rgb / acc.a, acc.a);
}

// ---------------------------------------------------------------- particles

struct ParticleVertex {
    float4 position : SV_Position;
    float2 local : TEXCOORD0;  // -0.5..0.5 across the quad
    float3 color : TEXCOORD1;  // shards
    float2 fade : TEXCOORD2;   // x: alpha or brightness, y: piece
};


ParticleVertex hidden() {
    ParticleVertex o;
    o.position = float4(0.0, 0.0, 0.0, 1.0);
    o.local = float2(0.0);
    o.color = float3(0.0);
    o.fade = float2(0.0);
    return o;
}

// Pixel look: particles are squares that move in steps of their own size, and blink out instead of fading.
float2 snapTo(float2 pos, float step) {
    return (floor(pos / step) + 0.5) * step;
}

float blinkOut(float life, float blinkTime) {
    if (life > blinkTime) return 1.0;
    return frac(life * 12.0) < 0.5 ? 1.0 : 0.0;
}

[pass(2)]
[primitive(4, 512)]
[shader("vertex")]
ParticleVertex shardVertex(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Shard s = shards[iid];
    if (s.life <= 0.0 || blinkOut(s.life, 0.35) == 0.0) return hidden();
    Game g = game[0];
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    origin += shakeOffset(g) * cell;

    float2 q = QUAD[vid];
    ParticleVertex o;
    o.position = toClip(origin + (snapTo(s.pos, s.size) + q * s.size) * cell);
    o.local = q;
    o.color = s.color;
    o.fade = float2(1.0, 0.0);
    return o;
}

[pass(2)]
[blend(BlendMode.Alpha)]
[shader("fragment")]
float4 shardFragment(ParticleVertex input) : SV_Target {
    return float4(input.color, 1.0);
}

[pass(3)]
[primitive(4, 256)]
[shader("vertex")]
ParticleVertex sparkVertex(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    Spark s = sparks[iid];
    if (s.life <= 0.0 || blinkOut(s.life, s.maxLife * 0.4) == 0.0) return hidden();
    Game g = game[0];
    float cell;
    float2 origin;
    boardLayout(cell, origin);
    origin += shakeOffset(g) * cell;

    const float size = SPARK_SIZE;
    float2 q = QUAD[vid];
    ParticleVertex o;
    o.position = toClip(origin + (snapTo(s.pos, size) + q * size) * cell);
    o.local = q;
    o.color = float3(0.0);
    o.fade = float2(1.0, float(s.piece));
    return o;
}

// Flat square in a pastel of the piece's hue, or white.
[pass(3)]
[blend(BlendMode.Additive)]
[shader("fragment")]
float4 sparkFragment(ParticleVertex input) : SV_Target {
    float piece = input.fade.y;
    float3 col = piece < -0.5
        ? float3(1.0)
        : saturate(abs(frac(piece / 7.0 + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
    return float4(lerp(float3(1.0), col, 0.5), 0.0);
}
