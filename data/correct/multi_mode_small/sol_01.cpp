#include <bits/stdc++.h>
using namespace std;

int main() {
    int t;
    cin >> t;

    vector<int> freq(6, 0);
    while (t--) {
        for (int v = 0; v <= 5; v++) {
            freq[v] = 0;
        }

        int n;
        cin >> n;
        for (int i = 0; i < n; i++) {
            int x;
            cin >> x;
            freq[x]++;
        }

        int best = 1;
        for (int v = 2; v <= 5; v++) {
            if (freq[v] > freq[best]) {
                best = v;
            }
        }

        cout << best << "\n";
    }

    return 0;
}
