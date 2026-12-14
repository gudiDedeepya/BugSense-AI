#include <bits/stdc++.h>
using namespace std;

int main() {
    int t;
    cin >> t;

    while (t--) {
        int n;
        cin >> n;

        vector<int> values(n);
        for (int i = 0; i < n; i++) {
            cin >> values[i];
        }

        int best_value = 1;
        int best_count = -1;
        for (int candidate = 1; candidate <= 5; candidate++) {
            int count = 0;
            for (int i = 0; i < n; i++) {
                if (values[i] == candidate) {
                    count++;
                }
            }
            if (count > best_count) {
                best_count = count;
                best_value = candidate;
            }
        }

        cout << best_value << "\n";
    }

    return 0;
}
