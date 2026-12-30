// Offline replay. Input per line: timestamp_ms accepted x_mm y_mm z_mm.
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

using Point = std::array<double, 3>;

int main() {
    Point previous{}, older{};
    int history = 0;
    long long last = -1;
    std::cout << std::setprecision(12);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream row(line);
        long long ms;
        int accepted;
        Point p;
        std::string extra;
        if (!(row >> ms >> accepted >> p[0] >> p[1] >> p[2]) ||
            row >> extra || ms <= last || (accepted != 0 && accepted != 1)) {
            std::cerr << "Invalid or unordered frame\n";
            return 1;
        }
        for (double x : p) if (!std::isfinite(x)) return 1;
        if (!accepted || (last >= 0 && ms - last != 50)) history = 0;
        last = ms;
        if (history == 2) {
            double residual = 0;
            for (int j = 0; j < 3; ++j)
                residual = std::hypot(residual, p[j] - 2 * previous[j] + older[j]);
            if (!std::isfinite(residual)) return 1;
            std::cout << residual << '\n';
        } else {
            std::cout << "NA\n";
        }
        if (accepted) {
            older = previous;
            previous = p;
            if (history < 2) ++history;
        }
    }
    return std::cin.bad() || last < 0 || !std::cout ? 1 : 0;
}
