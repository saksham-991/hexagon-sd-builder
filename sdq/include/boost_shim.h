// Maps the boost::regex subset used by the sources onto std::regex.
#pragma once
#include <regex>
#include <string>

namespace boost {
using regex = std::regex;
using smatch = std::smatch;
using sregex_iterator = std::sregex_iterator;

inline std::string regex_replace(const std::string &s, const std::regex &re, const std::string &fmt) {
    return std::regex_replace(s, re, fmt);
}
using std::regex_search;
} // namespace boost
