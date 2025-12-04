// #include <optional>

#include <data.h>

// y = ax + b -> returns `a` and `b`
// in case of vertical line -> returns std::nullopt
inline Point GetLineEquation(const Point& first, const Point& second) {
    Point diff = second - first;

    if (std::abs(diff.x) < kEps) {
        // return std::nullopt;
        return Point{0, 0};
    }

    StorageType a = diff.y / diff.x;
    StorageType b = first.y - a * first.x;

    return Point{a, b};
}

// start.x == end.x
// start.y < end.y
// returns ratio in which line crosses a vertical segment
inline StorageType GetLineIntersectionVertical(const Point& start, const Point& end,
                                               const Point& line) {
    // const auto& [a, b] = line;
    const auto& a = line.x;
    const auto& b = line.y;

    StorageType length = end.y - start.y;
    Point intersection{start.x, a * start.x + b};

    bool start_less = start.y < intersection.y;
    bool end_less = end.y < intersection.y;

    // different sides
    if (start_less ^ end_less) {
        return (intersection.y - start.y) * (1 / length);
    } else if (start_less) {  // same side bottom of the line
        return 1.0;
    } else {  // same side top of the line
        return 0;
    }
}

// start.x < end.x
// start.y == end.y
// returns ratio in which line crosses a horizontal segment
inline StorageType GetLineIntersectionHorizontal(const Point& start, const Point& end,
                                                 const Point& line) {
    // const auto& [a, b] = line;
    const auto& a = line.x;
    const auto& b = line.y;

    StorageType length = end.x - start.x;
    Point intersection{(start.y - b) / a, start.y};

    bool start_less = start.x < intersection.x;
    bool end_less = end.x < intersection.x;

    // different sides
    if (start_less ^ end_less) {
        return (intersection.x - start.x) * (1 / length);
    } else if (start_less) {  // same side to the left
        return 1.0;
    } else {  // same side to the right
        return 0.0;
    }
}

class SutherlandHodgman {
private:
    // looking if p is to the left from the edge
    static bool IsInside(const Point& p, const Point& edge_start, const Point& edge_end) {
        return ((edge_end.x - edge_start.x) * (p.y - edge_start.y) -
                (edge_end.y - edge_start.y) * (p.x - edge_start.x)) >= 0;
    }

    // Compute intersection point between two lines
    static Point ComputeIntersection(const Point& p1, const Point& p2, const Point& edge_start,
                                     const Point& edge_end) {
        double x1 = p1.x, y1 = p1.y;
        double x2 = p2.x, y2 = p2.y;
        double x3 = edge_start.x, y3 = edge_start.y;
        double x4 = edge_end.x, y4 = edge_end.y;

        double denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);

        if (std::abs(denom) < kEps) {
            // Lines are parallel or coincident, return midpoint
            return Point{(x1 + x2) / 2, (y1 + y2) / 2};
        }

        double t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom;

        return Point{x1 + t * (x2 - x1), y1 + t * (y2 - y1)};
    }

public:
    // to work properly verices of the `clip` should be stated counter-clockwise
    static Polygon Clip(const Polygon& subject, const Polygon& clip) {
        Polygon output = subject;

        // Process each edge of the clip polygon
        for (size_t i = 0; i < clip.vertices.size(); i++) {
            Point edge_start = clip.vertices[i];
            Point edge_end = clip.vertices[(i + 1) % clip.vertices.size()];

            Polygon input = output;
            output.vertices.clear();

            if (input.vertices.empty()) {
                break;
            }

            Point S = input.vertices.back();

            // Process each edge of the current input polygon
            for (size_t j = 0; j < input.vertices.size(); j++) {
                Point E = input.vertices[j];

                if (IsInside(E, edge_start, edge_end)) {
                    if (!IsInside(S, edge_start, edge_end)) {
                        // E is inside, S is outside -> add intersection
                        output.vertices.push_back(ComputeIntersection(S, E, edge_start, edge_end));
                    }
                    output.vertices.push_back(E);
                } else if (IsInside(S, edge_start, edge_end)) {
                    // S is inside, E is outside -> add intersection
                    output.vertices.push_back(ComputeIntersection(S, E, edge_start, edge_end));
                }

                S = E;
            }
        }

        return output;
    }
};

inline StorageType GetRectTriangleIntersectionArea(const Rectangle& rect,
                                                   const Triangle& triangle) {
    Polygon intersection = SutherlandHodgman::Clip(triangle.GetPoly(), rect.GetPoly());
    return intersection.CalcArea();
}
