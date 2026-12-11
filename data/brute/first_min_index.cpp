#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    cin >> n;

    vector<long long> values(n);
    for (int i = 0; i < n; ++i) {
        cin >> values[i];
    }

    long long minimum = *min_element(values.begin(), values.end());
    for (int i = 0; i < n; ++i) {
        if (values[i] == minimum) {
            cout << i + 1 << '\n';
            break;
        }
    }

    return 0;
}
