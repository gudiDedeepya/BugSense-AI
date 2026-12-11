#include <bits/stdc++.h>
using namespace std;

int main() {
    string value;
    cin >> value;

    string reversed = value;
    reverse(reversed.begin(), reversed.end());

    cout << (value == reversed ? "YES" : "NO") << '\n';
    return 0;
}
