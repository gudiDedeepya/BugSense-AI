#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    long long x;
    cin >> n >> x;

    vector<long long> values(n);
    for (int i = 0; i < n; ++i) {
        cin >> values[i];
    }

    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (values[i] > x) {
            ++count;
        }
    }

    cout << count << '\n';
    return 0;
}
