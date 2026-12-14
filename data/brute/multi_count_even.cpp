#include <bits/stdc++.h>
using namespace std;

int main() {
    int t;
    cin >> t;

    while (t--) {
        int n;
        cin >> n;

        int odd_count = 0;
        for (int i = 0; i < n; i++) {
            int x;
            cin >> x;
            odd_count += (x & 1);
        }

        int answer = n - odd_count;
        cout << answer << "\n";
    }

    return 0;
}
