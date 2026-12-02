using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

namespace LocalPrefixVerify
{
    internal struct ThreadAcc
    {
        public long CheckedAcc;
        public ulong LocalMaxD;
    }

    internal static class Program
    {
        static readonly int[] DeBruijnCtz = new int[64] {
            0, 1, 48, 2, 57, 49, 28, 3,
            61, 58, 50, 42, 38, 29, 17, 4,
            62, 55, 59, 36, 53, 51, 43, 22,
            45, 39, 33, 30, 24, 18, 12, 5,
            63, 47, 56, 27, 60, 41, 37, 16,
            54, 35, 52, 21, 44, 32, 23, 11,
            46, 26, 40, 15, 34, 20, 31, 10,
            25, 14, 19, 9, 13, 8, 7, 6
        };

        static int Ctz64(ulong v)
        {
            unchecked
            {
                ulong lsb = v & (ulong)(-(long)v);
                return DeBruijnCtz[(lsb * 0x03f79d71b4cb0a89UL) >> 58];
            }
        }

        static ulong Pent(ulong y) { return y == 0 ? 0UL : (y * (3 * y - 1)) >> 1; }
        static ulong Hexag(ulong z) { return z == 0 ? 0UL : z * (2 * z - 1); }

        static ulong Isqrt(ulong n)
        {
            if (n < 2) return n;
            ulong r = (ulong)Math.Sqrt((double)n);
            while ((r + 1) <= n / (r + 1)) r++;
            while (r > n / r) r--;
            return r;
        }

        static unsafe int Main(string[] args)
        {
            if (args.Length < 1 || args.Length > 2)
            {
                Console.Error.WriteLine("Usage: local_prefix_verify.exe <N> [D=250]");
                return 2;
            }
            ulong N = ulong.Parse(args[0]);
            ulong D = args.Length == 2 ? ulong.Parse(args[1]) : 250UL;
            if (N > 2000000000000UL || D < 32 || D > 5000)
            {
                Console.Error.WriteLine("Parameters out of safe bounds.");
                return 2;
            }

            Stopwatch sw = Stopwatch.StartNew();

            ulong A = Isqrt(N);
            if (A * A > N || (A + 1) * (A + 1) <= N) return 3;

            ulong AminusD = A > D ? A - D : 0;
            ulong maxUpper = (A + 1) * (A + 1) - 1;
            if (maxUpper > N) maxUpper = N;
            ulong R = maxUpper - AminusD * AminusD;
            if (A > 0)
            {
                ulong prevMinusD = (A - 1) > D ? (A - 1) - D : 0;
                ulong prevR = (A * A - 1) - prevMinusD * prevMinusD;
                if (prevR > R) R = prevR;
            }

            ulong wordCount = (R >> 6) + 4;
            ulong[] bits = new ulong[wordCount];

            List<ulong> hexList = new List<ulong>();
            for (ulong z = 0; ; z++)
            {
                ulong h = Hexag(z);
                if (h > R) break;
                hexList.Add(h);
            }
            ulong[] H = hexList.ToArray();

            for (ulong y = 0; ; y++)
            {
                ulong p = Pent(y);
                if (p > R) break;
                ulong rem = R - p;
                for (int i = 0; i < H.Length; i++)
                {
                    ulong h = H[i];
                    if (h > rem) break;
                    ulong s = p + h;
                    bits[s >> 6] |= 1UL << (int)(s & 63);
                }
            }
            double tBuild = sw.Elapsed.TotalSeconds;

            const int TILE_WORDS = 128;
            const int FIRST_SHIFTS = 48;

            long totalChecked = 0;
            long unresolvedCount = 0;
            ulong maxDUsed = 0;
            object lockObj = new object();
            List<ulong> unresolvedList = new List<ulong>();

            fixed (ulong* pBits = bits)
            {
                ulong* pSrcBase = pBits;
                long numA = (long)A + 1;

                Parallel.For(0L, numA,
                    () => new ThreadAcc(),
                    (long aLong, ParallelLoopState state, ThreadAcc acc) =>
                    {
                        ulong a = (ulong)aLong;
                        ulong sqBase = a * a;
                        ulong nextSq = (a + 1) * (a + 1);
                        ulong endIncl = nextSq - 1;
                        if (endIncl > N) endIncl = N;
                        ulong count = endIncl - sqBase + 1;

                        ulong limit = a < D ? a : D;
                        int firstEnd = (int)(limit + 1 < FIRST_SHIFTS ? limit + 1 : FIRST_SHIFTS);

                        ulong* diffs = stackalloc ulong[(int)limit + 1];
                        for (ulong d = 0; d <= limit; d++)
                        {
                            ulong xm = a - d;
                            diffs[d] = sqBase - xm * xm;
                        }

                        ulong* dst = stackalloc ulong[TILE_WORDS];

                        for (ulong block = 0; block < count; block += 64 * TILE_WORDS)
                        {
                            ulong numbers = count - block;
                            if (numbers > 64 * TILE_WORDS) numbers = 64 * TILE_WORDS;
                            int words = (int)((numbers + 63) >> 6);

                            for (int j = 0; j < words; j++) dst[j] = 0UL;

                            for (int d = 0; d < firstEnd; d++)
                            {
                                ulong diff = diffs[d] + block;
                                ulong* src = pSrcBase + (diff >> 6);
                                int off = (int)(diff & 63);
                                if (off == 0)
                                {
                                    for (int j = 0; j < words; j++) dst[j] |= src[j];
                                }
                                else
                                {
                                    int inv = 64 - off;
                                    for (int j = 0; j < words; j++)
                                    {
                                        dst[j] |= (src[j] >> off) | (src[j + 1] << inv);
                                    }
                                }
                            }

                            for (int j = 0; j < words; j++)
                            {
                                ulong gaps = ~dst[j];
                                if (j + 1 == words && (numbers & 63) != 0)
                                {
                                    gaps &= (1UL << (int)(numbers & 63)) - 1;
                                }
                                while (gaps != 0)
                                {
                                    int bit = Ctz64(gaps);
                                    gaps &= gaps - 1;
                                    ulong k = block + ((ulong)j << 6) + (ulong)bit;
                                    ulong d = (ulong)firstEnd;
                                    while (d <= limit)
                                    {
                                        ulong idx = diffs[d] + k;
                                        if (((pSrcBase[idx >> 6] >> (int)(idx & 63)) & 1UL) != 0)
                                            break;
                                        d++;
                                    }
                                    if (d > limit)
                                    {
                                        ulong badN = sqBase + k;
                                        bool found = false;
                                        for (ulong xx = 0; xx <= a; xx++)
                                        {
                                            ulong remN = badN - xx * xx;
                                            if (remN <= R)
                                            {
                                                if (((pSrcBase[remN >> 6] >> (int)(remN & 63)) & 1UL) != 0)
                                                {
                                                    found = true;
                                                    break;
                                                }
                                            }
                                            else
                                            {
                                                for (ulong zz = 0; ; zz++)
                                                {
                                                    ulong hv = Hexag(zz);
                                                    if (hv > remN) break;
                                                    ulong t5 = remN - hv;
                                                    if (t5 == 0)
                                                    {
                                                        found = true;
                                                        break;
                                                    }
                                                    ulong disc = 24 * t5 + 1;
                                                    ulong s = Isqrt(disc);
                                                    if (s * s == disc && (s + 1) % 6 == 0)
                                                    {
                                                        found = true;
                                                        break;
                                                    }
                                                }
                                                if (found) break;
                                            }
                                        }
                                        if (!found)
                                        {
                                            lock (lockObj)
                                            {
                                                unresolvedCount++;
                                                if (unresolvedList.Count < 50) unresolvedList.Add(badN);
                                            }
                                        }
                                    }
                                    else if (d > acc.LocalMaxD)
                                    {
                                        acc.LocalMaxD = d;
                                    }
                                }
                            }
                            acc.CheckedAcc += (long)numbers;
                        }
                        return acc;
                    },
                    acc =>
                    {
                        Interlocked.Add(ref totalChecked, acc.CheckedAcc);
                        lock (lockObj)
                        {
                            if (acc.LocalMaxD > maxDUsed) maxDUsed = acc.LocalMaxD;
                        }
                    }
                );
            }

            double tTotal = sw.Elapsed.TotalSeconds;
            Console.WriteLine("N=" + N + " A=" + A + " D=" + D + " R=" + R + " build_sec=" + tBuild.ToString("F3") + " total_sec=" + tTotal.ToString("F3") + " checked=" + totalChecked + " expected=" + (N + 1) + " unresolved=" + unresolvedCount + " max_d=" + maxDUsed);
            if (unresolvedList.Count > 0)
            {
                Console.WriteLine("UNRESOLVED: " + string.Join(", ", unresolvedList));
            }
            return (totalChecked == (long)(N + 1) && unresolvedCount == 0) ? 0 : 1;
        }
    }
}
