// The packed attention loop exposes one owner's slice via MtN::half.
// Score and candidate views are already advanced by the first row. Return
// the exclusive end in the original allocation, or zero for an invalid slice.
// Keep this independent of SYCL for exhaustive boundary tests.
struct Packed187 {
    static constexpr unsigned end(int packed, int full, int width, int half,
                                  int first, int count) noexcept {
        if (packed < 2 || packed > 8 || full != packed ||
            (width != 1 && width != 2 && width != 4) || half != width || count != width ||
            packed % width || packed / width < 2 || packed / width > 4 ||
            first < 0 || first > packed - width || first % width)
            return 0;
        return unsigned(first + width);
    }
};
