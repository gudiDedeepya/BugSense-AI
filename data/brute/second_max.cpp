#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    cin >> n;

    vector<long long> values(n);
    for (int i = 0; i < n; ++i) {
        cin >> values[i];
    }

    set<long long> distinct_values(values.begin(), values.end());
    if (distinct_values.size() < 2) {
        cout << "NONE\n";
    } else {
        auto second_largest = distinct_values.rbegin();
        ++second_largest;
        cout << *second_largest << '\n';
    }

    return 0;
}
