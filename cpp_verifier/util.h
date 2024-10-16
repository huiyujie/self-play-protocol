#ifndef UTIL_H
#define UTIL_H

#include <sstream>
#include <string>
#include <vector>

std::vector<std::string> split_string(const std::string &s, const char delimiter) {
    std::vector<std::string> seglist;
    std::string segment;
    std::stringstream t(s);
    while (std::getline(t, segment, delimiter)) {
        if (!segment.empty() && segment.back() == '\r') {
            segment.pop_back();  // Remove the last character (which is \r)
        }
        seglist.push_back(segment);
    }

    return seglist;
}

#endif
