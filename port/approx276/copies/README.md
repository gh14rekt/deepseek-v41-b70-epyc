# Card-to-card copies in FP16: copy test

Measured outside the engine on 2026-12-28, before the change was written. The engine now sends these values as FP16 when `mode276` asks for it: [results](../exchanges/README.md).

In layers whose experts all stay on the cards, every block of 256 tokens needs one exchange. Each card sends its strip of the middle activations (1,792 x 288 values) and, from the third block on, its slice of the finished output of an earlier block (256 x 640 values) to the seven other cards. Today both travel as FP32.

`copies16.cpp` repeats this exchange with eight cards, one thread per card, copies appended behind a short kernel, in the engine's order of peers. Median of 61 exchanges, three repeats, which agree within 0.02 ms.

| Exchange | ms |
|---|---:|
| FP32, as today | 2.37 |
| FP16, same layout | 1.53 |
| FP16, one block per sender | 1.47 |
| FP16, same layout, with conversion before and after | 1.59 |
| FP16, one block per sender, with conversion before and after | 1.54 |

FP16 with both conversions saves 0.78 ms per exchange, 33%. One block per sender saves only 0.05 ms more and changes the layout, so the engine should start with the same layout.

## What this may give

A prompt of 116K tokens runs 6,795 such exchanges. If all of the saving counted, that would be 5.3 of about 65 s, or 8%. This is an upper bound: the cards compute the next block during the exchange, so the gain ends where computing takes longer than copying. The other exchanges of a prompt would come on top. The dense XMX rows shorten the computing part, so the two changes should help each other. All of this needs a measurement in the engine.

## Range and rounding

- The middle activations cannot overflow FP16: the gate and the other factor are limited to 10 and the six expert weights add up to 1.5, so a value stays within 150 (FP16 ends at 65,504).
- The finished outputs have no such limit in the code. Their real range must be measured before they are sent as FP16.
- FP16 keeps 11 bits. The expert kernels split their input into an FP16 part and an FP16 rest. With FP16 input the rest is zero, so a second step could drop it.
