#include <bits/stdc++.h>
using namespace std;

int main() {
    int t;
    cin >> t;

    int cnt = 0;
    vector<int> a;
    while (t--) {
        cnt = 0;
        a.clear();

        int n;
        cin >> n;
        for (int i = 0; i < n; i++) {
            int x;
            cin >> x;
            a.push_back(x);
        }

        for (int i = 0; i < (int)a.size(); i++) {
            if (a[i] % 2 == 0) {
                cnt++;
            }
        }

        cout << cnt << "\n";
    }

    return 0;
}
