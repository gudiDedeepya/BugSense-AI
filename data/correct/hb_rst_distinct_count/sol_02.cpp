#include <bits/stdc++.h>
using namespace std;
static int frequency[1001];
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    memset(frequency, 0, sizeof(frequency));
    int n, distinct = 0;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int value;
      cin >> value;
      if (frequency[value]++ == 0) ++distinct;
    }
    cout << distinct << '\n';
  }
}
