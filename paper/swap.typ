#import "style.typ": *

#titleline[E][Which answer changed?]

#sub[Can two readings teach a model to answer in one?]

We added a #link(home + "/blob/959b061ca27a0c3a31a1cec09d08ca7abdf0ae77/prospect/pairs.md")[secondary plan] while the main study was running and before opening the exam key. The two-view voter uses no source answers during adaptation. On the 16 support inputs we run the initial checkpoint in both displays. Call its scaled margins $m_0$ and $m_1$. The teacher chooses the answer displayed as B in the first prompt when $m_0 > m_1$. It breaks ties in favor of A in the first display.

We write $b=(m_0+m_1)/2$ and $c=(m_0-m_1)/2$. The display margins are $b+c$ and $b-c$. Swapping the prompts changes the sign of $c$ and leaves $b$ fixed. This construction has precedents in both permutation distillation and mirrored binary decisions #ref("liusie2024teacher","buchanan2026innate","ok2026bias"). Prior work already trains rank-one adapters without labels to reduce order effects and examines cross-dataset transfer #ref("guda2025debias").

Our fit targets $c$ in one order and $-c$ in the other. At the initial weights the required adjustment is $-b$ for both displays. After earlier edits it is $-b - x_j^top u$ in display $j$. We apply the same regularized update as in Section 3 to 32 rows in place of 16. Each reference answer for voting or checking is the frozen teacher’s choice. The student is tested in the scheduled display. A teacher can be consistently wrong.

#sub[Which part requires a model decision?]

The arithmetic control uses these same candidate weights and probes with a largest-count vote and a veto. Two fixed policies deploy every correction, either globally or privately. At each checkpoint two more policies refit the projection from scratch using all earlier support rows in both displays, one with the frozen teacher and one with the true labels. A final control subtracts the mean midpoint over the same earlier inputs. These pooled controls get no inputs from the untouched panel. A paired reading on each new query remains a separate, two-pass baseline.

#sub[Checking both orders at the same weights]

There is an important difference between *reversing a training stream* and *reversing a question*. In the former, earlier decisions can yield different parents. For the latter, we hold the parent fixed and count whether it gets zero, one or two displays of a question right. A move from zero to two adds two correct displays. Resolving a split adds one if both answers become right and costs one if both become wrong. This accounting depends only on choices.

For a second diagnostic let $A_(i j)$ be mean accuracy over displays after combining the midpoint at state $i$ with the contrast at state $j$, where 0 denotes the initial state and 1 the endpoint. The two-factor Shapley allocation averages the effect of replacing the midpoint first and last #ref("kumar2020shapley"),

$ phi_b = ((A_(1 0)-A_(0 0)) + (A_(1 1)-A_(0 1)))/2,
  quad phi_c = A_(1 1)-A_(0 0)-phi_b. $

Scale matters. Let the correct letters be B then A. Starting at $(1,-1)$, the margins can change to $(1,3)$ or to $(5,3)$. Either way accuracy falls from one to one half. In the first case $A_(1 0)=1/2$ and $A_(0 1)=0$, so $phi_b=0$. In the second, $c$ is unchanged and $phi_b=-1/2$. We use each prompt’s original RMS in both states. The allocation alone cannot establish a change in knowledge.
