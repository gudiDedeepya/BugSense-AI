#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  static long long values[100005];
  int i = 0;
  while (i < n) cin >> values[i++];
  long long answer = 0;
  i = 0;
  while (i < n) answer += values[i++];
  cout << answer << '\n';
}
