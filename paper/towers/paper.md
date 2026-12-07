<h1 class="title">One Token Late: Splitting a Language Model Across Home Computers with One Network Exchange per Token</h1>

<div class="authors">Mohamed Taha Mohamed Ahmed Elrazky <a href="https://orcid.org/0009-0007-7019-5121">(ORCID 0009-0007-7019-5121)</a><br>MT THEMES LTD (DeepNile), London, United Kingdom<br>Preprint, version 1, 7 December 2026</div>

<div class="abstract" markdown="1">
<h2>Abstract</h2>

We want large language models to run on ordinary computers in people's homes, pooled over the internet. Today the obstacle is the network, not the arithmetic. A language model writes text one token at a time (in this paper a token is one byte, about one letter), and each token passes through all of the model's layers, a stack of steps computed in order. When the layers are split across machines, every token must travel through every machine and back, so each machine added makes every token slower.

We study a model built to be split instead. It is made of smaller models that have all the layers but fewer numbers in each, which we call *towers*, one per machine. Before some of its layers, each tower sends the others a short list of numbers, a *link*, and the others use it one token later. Because of that one-token delay, every machine already has what it needs when a token starts. The machines compute at the same time and exchange messages once per token, whatever the model's depth.

We train and test this design at small scale: models of 38 and 81 million learned numbers (parameters), trained on enwik8, 100 MB of Wikipedia text. Quality is measured in bits per byte, where lower is better and two training runs of the same model differ by 0.3–0.8%.

- **Quality.** Four towers are 1.45% worse than an ordinary model of the same size and depth. That is close to a Parallel Track model, which synchronises six times per token, and ahead, in both runs, of the same links used within the token.
- **Speed.** On two machines in different homes (round trip 10 ms), the towers produced a token in a median 15–20 ms, against 35 ms for the ordinary model split by layers. Our cost model predicts a 1.7-fold gain; part of the rest came from a fault in our link software. Both machines chose the same byte at every position. At this small size, one machine alone was still faster.
- **Faults.** Trained with injected faults, the towers lose 6–10% in quality while a machine is missing, instead of 32–64%, at a price of 0.56% when nothing fails; this fault-tolerant version is 2.0% behind an ordinary model. A spare machine can rebuild a failed tower exactly from logged messages.
- **More towers.** Doubling the number of towers at a fixed tower width widened the gap to an ordinary model of the same size from 2.0% to 3.1% (by 0.34 and 1.91 points in the two runs).

We could not convert a model trained in the ordinary way into towers, so a network using this design must train its own models. All results are at small scale, and we state what they do not show.
</div>

<div class="gloss" markdown="1">
**The idea in four sentences.** A language model writes one token at a time, and each token needs the whole model. Split by layers across homes, a token walks from machine to machine and pays the internet's delay at every step. Split instead into narrow full-depth towers that share small messages one token late, every machine works on the same token at the same time and pays the delay once. This paper measures what that costs in quality, what it gains in speed, and how it survives machines that fail.

**Terms used in this paper**

- **Token:** the piece of text a model writes at a time; here one byte. Writing text token by token is called **decoding**.
- **Layer:** one of the steps a model applies in order to each token (12 here, numbered 0 to 11).
- **Hidden state** or **stream:** the model's working numbers for a token as it passes through the layers.
- **Tower:** a narrow model with all the layers, run on one machine. A **link** is the short list of numbers a tower sends to the others.
- **Dense model:** an ordinary, unsplit model of the same size, used for comparison.
- **Bits per byte:** how well a model predicts the next byte; lower is better.
- **Parameters:** the numbers a model learns in training; a model's size is how many it has.
- **One-way delay:** the time a message takes to reach the other machine, about half the round trip.
</div>

## 1&ensp;Introduction

Serving large language models is concentrated in a few very large data centres. Amazon, Alphabet and Meta spent about $170B on capital projects in 2024 and, as of October 2026, guided $550–570B for 2026 [1]. Data centres used about 415&nbsp;TWh of electricity in 2024, about 1.5% of the world's [2]. At the same time, many people own a computer with a capable graphics card or a fast processor that is idle much of the day. DeepNile, the project this work belongs to, aims to run large open models on such computers, pooled over the internet. We do not claim here that this is cheaper or uses less energy than a data centre; we have not measured that. This paper asks a narrower, technical question: can one model be split across computers in different homes without the network making it too slow to use?

**The obstacle is latency.** A model produces text one token at a time, and each token needs a pass through the whole model. On one machine a token costs only that machine's compute. Writing text this way is called decoding. Split across machines, a token also pays for the network, and between homes the network is slow: a message takes milliseconds to arrive (5&nbsp;ms one way between the two homes we measured), against microseconds inside a server. The common way to split a model on home hardware is by layers [3, 4, 5, 6]: each machine holds a block of consecutive layers, and a token's working numbers (its hidden state) pass through the machines in turn before the chosen token returns. With *N* machines a token pays *N* one-way trips on top of all the machines' compute, so every machine added makes every token slower. Splitting each layer across machines (tensor parallelism [7]) is worse over the internet: it waits for the network twice in every layer.

**Our approach is to change the model, not the system.** We build the model from *N* narrow transformers, each as deep as the whole model, one per machine. We call them towers. They are joined by small messages, which we call links, and every link is used one token after it was sent. When a token starts, every machine already holds the links it needs, so all machines compute the token at the same time. At the end, each machine sends one message to each of the others: its links for the next token, and its share of the output scores. Every machine then adds the shares in the same order and chooses the same next token. A token costs one machine's share of the compute plus one one-way trip, however deep the model (Figures 1 and 2). The number of machines changes only how much each machine sends and how long the slowest message takes.

**What must be true for this to be useful.** We ask four questions, and the paper is organised around them:

- **Q1, quality:** how much worse is such a model than an ordinary model of the same size?
- **Q2, speed:** on real machines in different homes, is it faster than the other ways of splitting, and do the machines always agree on the token?
- **Q3, reliability:** what happens when a machine is slow, its messages are lost, or it disappears?
- **Q4, scale:** what do more towers, or wider towers, cost?

**What we found**, at 38M and 81M parameters on enwik8:

- **Q1:** four towers are 1.45% worse than an ordinary model of the same size. That is close to Apple's Parallel Track design, which synchronises six times per token, and ahead, in both runs, of the same links used without the delay (Section 5.1).
- **Q2:** between two homes the towers were 1.8–2.3 times faster than the same-size model split by layers (the cost model of Section 2.2 predicts 1.7), and the two machines chose the same byte at every position in every run. A test with four programs on one computer, with the internet's delay imitated, matched the cost model within 1&nbsp;ms. At this small size one machine alone was still faster than any split, because the whole model's compute per token (about 6&nbsp;ms) is no longer than one trip over the network (Section 5.2).
- **Q3:** towers trained for a perfect network suffer badly when a tower fails, by 32–64%. Trained with injected faults, they lose 6–10%, at a price of 0.56% when nothing fails, which puts them 2.0% behind an ordinary model. A spare machine rebuilds a failed tower exactly from the messages the others have logged (Section 5.3).
- **Q4:** two towers are about as good as four, but eight narrow towers lose 3.5%. Doubling the number of towers at a fixed width widened the gap to an ordinary model from 2.0% to 3.1%, clearly in one run of two (Section 5.4).

We also report what did not work (Section 6). We could not turn a model trained in the ordinary way into towers: its quality collapsed, and healing it by light further training recovered only part of it.

**What is ours and what is not.** Building a model from narrow parallel tracks is not our idea. Apple's Parallel Track Transformers [8] and Kog's Delayed Tensor Parallelism [9] do it for graphics cards inside one server, exchanging information inside every token. StagFormer [10] delays information by one token along the depth of a model, and DistriFusion [11] and AsyncDiff [12] let devices use each other's results from the previous step of an image model. What we add is a width split of a language model in which every exchange is delayed by a whole token, so that decoding needs one message per token. We also train such models to survive lost messages and failed machines, and we run them across two homes over ordinary internet lines. We found no earlier work that does any of these.

## 2&ensp;How a model is split today, and what it costs per token

### 2.1&ensp;Decoding is sequential

A language model writes one token, then reads it back to write the next. Each token needs a full pass through the model, and the next token cannot start before the previous one is chosen. Speed in conversation is therefore set by the time per token. When the model runs on several machines, the network delay is added to that time as many times as the machines must wait for each other within one token.

### 2.2&ensp;Three ways of splitting, and the network cost of each

Let *c* be one token's compute time for the whole model on one machine, *d* the one-way delay between machines, and *L* the number of layers. We assume messages small enough that bandwidth does not matter, and we count only the waits:

- **Split by layers** (pipeline, used by Petals, prima.cpp, Parallax and BloomBee [3, 4, 5, 6]). Each of *N* machines holds *L*/*N* consecutive layers. A token's hidden state passes through all of them, and the chosen token returns to the first, so a token costs about *c*&nbsp;+&nbsp;*N*&thinsp;*d*. The compute is not shared out in time, because the machines work one after another. Each machine added adds one trip.
- **Split within each layer** (tensor parallelism [7]). Every machine holds a slice of every layer, and the slices are combined twice per layer, so a token costs about *c*/*N*&nbsp;+&nbsp;2*L*&thinsp;*d*.
- **Narrow tracks joined every *D* layers** (Parallel Track [8]). Every machine holds a narrow model of full depth, and the tracks are averaged every *D* layers within the token, so a token costs about *c*/*N*&nbsp;+&nbsp;(*L*/*D*)&thinsp;*d*.
- **Towers with links one token late** (this paper, Section 3). Every machine holds narrow towers of full depth that exchange messages once, at the end of the token, so a token costs about *c*/*N*&nbsp;+&nbsp;*d*.

With *L*&nbsp;=&nbsp;12 and *d*&nbsp;=&nbsp;5&nbsp;ms, the network adds 10&nbsp;ms per token to a split by layers over two machines, 120&nbsp;ms to tensor parallelism, 30&nbsp;ms to tracks joined every two layers and 5&nbsp;ms to towers. Figure 2 draws these timelines for two machines. We call these formulas the *cost model*; Section 5.2 checks them against measurement.

<figure>
<img src="fig_towers.svg" alt="A model split by layers across two machines, and a towers model across four machines" width="640">
<figcaption><b>Figure 1.</b> (a) A model split by layers: each machine holds a block of layers, the hidden state passes from one machine to the next, and the chosen token returns, so the machines work one after another. (b) A towers model: each machine holds one narrow tower of full depth. The towers exchange small links, which the receivers use one token later, so all machines work on the same token at the same time. At the end of the token, every machine adds the towers' output shares and chooses the same next token.</figcaption>
</figure>

<figure>
<img src="fig_timeline.svg" alt="One token's timeline on two machines for three ways of splitting" width="620">
<figcaption><b>Figure 2.</b> One token on two machines, for three ways of splitting the same model, drawn from the cost model of Section 2.2 with illustrative numbers (6&nbsp;ms of compute per token for the whole model, a 5&nbsp;ms one-way trip). Blue bars are compute and orange arrows are messages. Split by layers, the machines take turns and the token pays two trips. With towers, both machines compute at once and the token pays one trip. With tracks joined every two layers, the token waits for the network six times.</figcaption>
</figure>

### 2.3&ensp;What homes add

Two properties of home connections shape the design. First, latency is milliseconds, not microseconds, so the number of waits per token matters far more than the amount of compute saved. Second, upload bandwidth is limited, often to tens of megabits per second, so the messages must be small. On one evening of measurement, messages of up to about 1.5&nbsp;KB per machine per token travelled at the speed of a single packet and larger ones were slower (Appendix B); on another, our link software slowed messages above about 2&nbsp;KB (Appendix C).

## 3&ensp;The towers model

### 3.1&ensp;Towers

A towers model has *N* towers. Tower *i* is a pre-norm transformer of width *w* and depth *L*, with its own attention heads (each 64 wide), rotary positions, RMS normalisation and a GELU MLP of width *h*. The byte embedding has width *Nw*, and tower *i* takes its *i*-th slice. At the output, the towers' final states *z*<sub>1</sub>,&nbsp;&hellip;,&nbsp;*z*<sub>*N*</sub> are concatenated, normalised by their joint RMS, scaled by a learned gain *g* and multiplied by one output matrix *W* of size 256&nbsp;&times;&nbsp;*Nw*, since our models predict bytes. Splitting *W* and *g* into the towers' column blocks gives

<div class="eq">logits = (1/<i>r</i>) &sum;<sub><i>i</i></sub> <i>W</i><sub><i>i</i></sub>&thinsp;(<i>g</i><sub><i>i</i></sub> &odot; <i>z</i><sub><i>i</i></sub>),&emsp;&emsp;<i>r</i> = ( &sum;<sub><i>i</i></sub> &Vert;<i>z</i><sub><i>i</i></sub>&Vert;<sup>2</sup> / <i>Nw</i> )<sup>1/2</sup>.<span class="eqno">(1)</span></div>

So machine *i* can compute alone its share *W*<sub>*i*</sub>(*g*<sub>*i*</sub>&nbsp;&odot;&nbsp;*z*<sub>*i*</sub>), 256 numbers, and one more number, &Vert;*z*<sub>*i*</sub>&Vert;<sup>2</sup>. Every machine adds the shares in the same order and divides by the same *r*.

### 3.2&ensp;Links, one token late

Without links, the towers would be *N* separate small models, and their sum is a poor model (Section 5.1). Links let each tower see what the others are doing. We number the layers from 0 to *L*&minus;1 and write <i>z</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup>(<i>t</i>) for the stream of tower *i* entering layer *l* at position *t*. Before each layer *l* in a chosen set &#x2112;, every tower emits a link and adds a projection of the other towers' links from &delta; positions earlier:

<div class="eq"><i>m</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup>(<i>t</i>) = <i>S</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup>&thinsp;<i>z</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup>(<i>t</i>),&emsp;&emsp;<i>z</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup>(<i>t</i>) &larr; <i>z</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup>(<i>t</i>) + <i>A</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup>&thinsp;[&thinsp;<i>m</i><sub><i>j</i></sub><sup>(<i>l</i>)</sup>(<i>t</i> &minus; &delta;)&thinsp;]<sub><i>j</i>&ne;<i>i</i></sub><span class="eqno">(2)</span></div>

In Eq.&nbsp;(2), <i>S</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup> shrinks the tower's stream to *k* numbers, and <i>A</i><sub><i>i</i></sub><sup>(<i>l</i>)</sup> maps the other towers' links back to the tower's width. *A* starts at zero, so training begins from independent towers.

**Why the delay matters.** With &delta;&nbsp;=&nbsp;0 (*same-token* links), a tower cannot compute layer *l* until the other towers have computed layer *l*&minus;1 of the same token, so every linked layer is a network wait. With &delta;&nbsp;=&nbsp;1 (*late* links, our design), the links a tower needs for token *t* were produced at token *t*&nbsp;&minus;&nbsp;1. They arrived with the previous token's message, before token *t* began, so no tower waits inside a token. At the first position, the delayed links are zero.

In training, all positions are processed at once, and the delay is just a shift of the link sequence by one position. Training therefore costs the same as for towers without links, plus the link matrices. We use two link layouts: links before every layer (&#x2112;&nbsp;=&nbsp;{1,&nbsp;&hellip;,&nbsp;11}, *k*&nbsp;=&nbsp;64), and the *recipe* layout, links before every second layer that are a little wider (&#x2112;&nbsp;=&nbsp;{1,&nbsp;3,&nbsp;&hellip;,&nbsp;11}, *k*&nbsp;=&nbsp;96).

### 3.3&ensp;Decoding: one message per token

For token *t*, every machine computes its towers from the links of token *t*&nbsp;&minus;&nbsp;1. It then sends every other machine one message: its towers' links for token *t* (|&#x2112;|&thinsp;*k* numbers per tower) and its output share (257 numbers per machine: the sum of its towers' shares and of their squared norms). It waits for the others' messages, adds the shares as in Eq.&nbsp;(1) and chooses the token. All machines choose the same token, because they add the same numbers in the same order. When a message is sent at reduced precision, its sender uses its own rounded numbers too. If *c*&prime; is the slowest machine's compute for its towers, the time per token is

<div class="eq"><i>T</i><sub>towers</sub> &asymp; <i>c</i>&prime; + <i>d</i>.<span class="eqno">(3)</span></div>

With one tower of 256 per machine and links before every layer, a machine's message is 704 link numbers and 257 output numbers, about 1&nbsp;KB at 8 bits.

### 3.4&ensp;When something goes wrong

In this protocol a tower's links travel in the same message as its output share, so a link is never late on its own. A slow message delays the token. A machine that stops answering must be detected, for example by a deadline. Decoding can then go on without its towers, using Eq.&nbsp;(1) summed over the remaining towers, until a spare machine takes over. The spare needs the failed tower's state for the text so far: the keys and values of every earlier position. It can rebuild them exactly if every machine keeps the links it has received during the session. It runs the tower over the past in one pass, from the text and the logged links, as in training.

Links could be lost or arrive late on their own only in a transport that sends them apart from the output shares, for example as unreliable packets sent as soon as each layer is computed. We have not built such a transport. We still measure link faults (Section 5.3), because a model that tolerates them leaves room for one.

### 3.5&ensp;Training with injected faults

To make the towers tolerate faults, we inject them in training. At each position, each tower's links (at all linked layers together) are replaced by zeros with probability *p*<sub>loss</sub>, or taken from two positions back instead of one (*stale* links) with probability *p*<sub>stale</sub>. In a fraction *p*<sub>fail</sub> of the training sequences, one tower, chosen at random, *fails* for the whole sequence: it sends no links, and the output is made from the other towers alone (Eq.&nbsp;(1) with its sum and *r* over the remaining towers). We call *p*<sub>loss</sub>&nbsp;=&nbsp;*p*<sub>stale</sub>&nbsp;=&nbsp;0.1 and *p*<sub>fail</sub>&nbsp;=&nbsp;0.2 *full* fault injection, and half of each *mild*. The **recipe** used in Sections 5.3.4 and 5.4 is mild fault injection from the first step, together with the recipe link layout.

## 4&ensp;Experimental setup

**Data and measure.** We use enwik8, the first 10<sup>8</sup> bytes of an English Wikipedia dump [30], modelled byte by byte, with the usual split: 90M bytes for training, 5M for validation and 5M for test. Quality is measured in bits per byte (lower is better) on windows of 512 bytes taken every 256 bytes, scoring the last 256 bytes of each window, so that every scored byte has at least 256 bytes of context. Unless a table says otherwise, numbers are on the whole test split. Fault measurements use its first 512K bytes. For scale, two training runs of the same model differ by 0.3–0.8% (Table 2).

**Models.** Every model has 12 layers and attention heads of width 64. We compare models at equal parameter count: for each model, we set the width of its MLP (the feed-forward part of each layer) so that its size matches, within 0.06%, that of the ordinary (*dense*) model it is compared with. Table 1 lists every model in the paper.

<div class="caption"><b>Table 1.</b> Every model in this paper. All have 12 layers. <i>Stream</i> is the total width of the towers side by side; pt2's four tracks share one stream of 256, averaged across tracks every two layers. The towers of Section 5.4 and the recipe use links before every second layer, of 96 numbers; Section 5.1's towers use links before every layer, of 64 numbers.</div>

| Model | Section | Shape | Stream | MLP width | Parameters |
|:--|:--|:--|--:|--:|--:|
| dense | 5.1 | one ordinary transformer, 512 wide | 512 | 2048 | 38.02M |
| late (ours) | 5.1 | 4 towers of 256, links one token late | 1024 | 895 | 38.01M |
| sync | 5.1 | 4 towers of 256, links in the same token | 1024 | 895 | 38.01M |
| pt2 | 5.1 | 4 tracks of 256, averaged every 2 layers [8] | 256, shared | 1028 | 38.00M |
| nolinks | 5.1 | 4 towers of 256, no links | 1024 | 1012 | 38.00M |
| recipe | 5.3, 5.4 | 4 towers of 256, the recipe | 1024 | 916 | 38.00M |
| 2 &times; 512 | 5.4 | 2 towers of 512, the recipe | 1024 | 452 | 38.00M |
| 8 &times; 128 | 5.4 | 8 towers of 128, the recipe | 1024 | 1076 | 38.00M |
| 8 &times; 256 | 5.4 | 8 towers of 256, the recipe | 2048 | 916 | 80.73M |
| dense 80M | 5.4 | one ordinary transformer, 768 wide | 768 | 2821 | 80.72M |
| whole end layers | 5.4 | first and last layer whole, 4 towers of 256 between | 1024 | 1800 / 450 | 37.98M |

**Training.** Every model is trained the same way: 20,000 steps of 32 sequences of 512 bytes (3.6 passes over the training bytes), AdamW with learning rate 6&middot;10<sup>&minus;4</sup>, &beta;&nbsp;=&nbsp;(0.9,&nbsp;0.95) and weight decay 0.1 (none on the norms), 1,000 warm-up steps and a cosine decay to 6&middot;10<sup>&minus;5</sup>, gradient clipping at 1.0, dropout 0.1, bfloat16. Each model is trained twice, with seeds 0 and 1, except where a table says one run. Within a seed, every model starts from the same random state and sees the same sequences in the same order, so differences between models can be read run by run. The short runs of Section 5.3.3 use 3,000 steps.

**Equal size is not equal compute.** A towers model's stream is wider than an ordinary model's of the same size (1024 against 512 here), so per token its key&ndash;value cache is twice as large and its attention scores cost twice as much. On our one consumer graphics card (an RTX&nbsp;4060 with 8&nbsp;GB), a four-tower model trained in about 4.2 hours and the dense model in 2. The links are 7.6% of the parameters of Section 5.1's towers. All models share one learning rate, which we did not tune per model.

**Machines.** All training ran on the one graphics card above. The two-machine runs of Section 5.2 use a Windows desktop with an AMD Zen&nbsp;4 processor and a Mac with Apple silicon, in two different homes on ordinary home internet lines, joined by our own encrypted peer-to-peer link software with no relay in the path. Both run the trained models in plain NumPy on the CPU.

## 5&ensp;Results

### 5.1&ensp;Q1: quality at equal size

<div class="caption"><b>Table 2.</b> Bits per byte on the test split after 20,000 steps, two runs per model (towers without links: one run). <i>Waits</i> counts the exchanges per token if each tower or track ran on its own machine. <i>vs dense</i> is the ratio of the means.</div>

| Model | Waits per token | Run 1 | Run 2 | Mean | vs dense |
|:--|--:|--:|--:|--:|--:|
| dense | &ndash; | 1.1984 | 1.2056 | 1.2020 | &ndash; |
| pt2 | 6 | 1.2147 | 1.2185 | 1.2166 | +1.21% |
| late (ours) | 1 | 1.2164 | 1.2224 | 1.2194 | +1.45% |
| sync | 12 | 1.2267 | 1.2370 | 1.2319 | +2.49% |
| nolinks | 1 | 1.2614 | &ndash; | &ndash; | +5.26% (run 1) |

Four towers with late links end 1.50% and 1.39% behind the dense model of the same size and depth (Table 2). Parallel Track, which synchronises six times per token, is ahead of them in both runs, by 0.14% and 0.32%. With two runs we cannot tell whether this small difference is real; either way, our towers reach about the same quality with one wait per token instead of six.

The same towers with links used within the token are behind ours in both runs, by 0.85% and 1.19%. Delaying the links by a token cost no quality here; the delayed links were ahead in both runs. Removing the links costs 3.7% in the one run we have: the towers fall from 1.5% to 5.3% behind the dense model. So the links carry real information between towers, and most of it survives being a token late.

The first run of the late towers was stopped once, at step 4,000, and resumed from a save point that did not keep the random state. After that step, its dropout masks differ from those of an uninterrupted run.

<figure>
<img src="fig_gap.svg" alt="Gap to the dense model during training for the four split models" width="560">
<figcaption><b>Figure 3.</b> The gap to the dense model during training, in percent of its bits per byte, on the first 0.5M bytes of the validation split, every 1,000 steps, in the first run.</figcaption>
</figure>

During training (Figure 3), the late towers stay 2.0–2.6% behind the dense model on the validation sample from step 2,000 to the end, so at this budget the gap is not closing quickly. On the full test split it is smaller. The same-token links are behind the late links at every evaluation point: by 2–5% in the first 4,000 steps, and by 0.7–0.9% from step 13,000. For scale, a 12-layer character transformer with 44M parameters, trained far longer and with auxiliary losses, reaches 1.11 bits per character on enwik8 [31]. Our models see 3.6 passes and are far from converged.

### 5.2&ensp;Q2: speed between two homes, and agreement

**Setup.** We ran the trained models of Section 5.1 (first run) on the two machines of Section 4, whose round trip had a median of 10.3&nbsp;ms. Towers 0–1 ran on one machine and towers 2–3 on the other. For the dense model split by layers, each machine held six layers; per token, the first machine sent its 512 numbers and the second returned the chosen byte. We fed the first 512 bytes of the test split one byte at a time, as in decoding but with the true text as input, chose the most probable byte at each position, and recorded the byte each machine chose and the time taken. Each configuration ran three times, in rotation.

The towers' message can be sent at four precisions. 32-bit and 16-bit messages send floats. *q8* sends the links in 8 bits, with one scale per 64 numbers, and the output shares in 16 bits. *q4* sends the links in 4 bits and the output shares in 8. The other models ran at the precisions shown in Table 3, so precision is not matched across models. We did not measure bits per byte with 8-bit or 4-bit messages; the counts of matching bytes below show how often they changed the choice.

<div class="caption"><b>Table 3.</b> Two machines in different homes (round trip 10.3&nbsp;ms). The medians are per run. The pooled median and 95th percentile are over all 1,536 tokens of the three runs. The cost model is Eq.&nbsp;(3) and Section 2.2's formulas, with each run's own measured compute and round trip: the slower machine's compute plus the waits times half the round trip (for the split by layers, both machines' compute plus one round trip).</div>

| Configuration | Waits | Bytes per token | Median ms per token, three runs | Pooled median / 95th pct. | Cost model, ms |
|:--|--:|--:|--:|--:|--:|
| late, q4 | 1 | 1,065 | 15.5, 14.0, 17.7 | 15.1 / 42.5 | 11.3&ndash;12.6 |
| late, q8 | 1 | 2,021 | 18.4, 20.1, 17.6 | 18.4 / 37.8 | 11.4&ndash;13.0 |
| late, 16-bit | 1 | 3,341 | 18.4, 18.9, 18.2 | 18.5 / 30.0 | 11.5&ndash;12.6 |
| late, 32-bit | 1 | 6,669 | 19.6, 19.6, 19.7 | 19.6 / 30.9 | 11.4&ndash;12.4 |
| nolinks, q8 | 1 | 525 | 10.6, 11.4, 15.0 | 11.8 / 34.9 | 11.2&ndash;12.1 |
| dense, split by layers, 16-bit | round trip | 1,037 | 36.6, 35.4, 33.4 | 34.6 / 45.7 | 20.9&ndash;21.0 |
| dense, split by layers, 32-bit | round trip | 2,061 | 37.6, 33.9, 35.0 | 35.1 / 45.2 | 21.0&ndash;21.1 |
| pt2, 16-bit | 6 | 3,126 | 47.3, 75.6, 75.5 | 70.7 / 105.0 | 42.9&ndash;43.2 |
| sync, q8 | 12 | 2,120 | 93.1, 91.2, 92.3 | 92.1 / 126.8 | 75.7&ndash;75.8 |

**The machines always agreed.** In all 21 runs of the seven width-split configurations, both machines chose the same byte at every position. That byte matched the whole model on one machine at all 512 positions with 32-bit and 16-bit messages, at 511 with q8, and at 506 with q4.

**The number of waits decides the speed** (Table 3). Each machine's own compute per token was 6–8&nbsp;ms for two towers on the desktop and 4.7–6.7&nbsp;ms on the Mac; Parallel Track and same-token links took 12–14&nbsp;ms on the Mac, because of their many short steps. By pooled medians, the late towers took 15–20&nbsp;ms per token. That is 1.8–2.3 times faster than the dense model split by layers (35&nbsp;ms), 3.6–4.7 times faster than Parallel Track (71&nbsp;ms) and 4.7–6.1 times faster than same-token links (92&nbsp;ms), with the same trained weights. The cost model predicts the towers to be about 1.7 times faster than the split by layers (12 against 21&nbsp;ms). The measured ratio is larger because the split by layers ran further above its cost model (12–17&nbsp;ms per run) than the late towers did (1–8&nbsp;ms). The slowest tokens are slower than the medians suggest. At the 95th percentile the towers with q4 messages took 42.5&nbsp;ms, close to the split by layers' 45–46&nbsp;ms; with 32-bit messages they took 30.9&nbsp;ms.

Every configuration ran above its cost model, except the towers without links in two of their three runs, and by different amounts: 1–8&nbsp;ms for the late towers, 12–17&nbsp;ms for the split by layers and same-token links, and 4&nbsp;ms, then 32&nbsp;ms twice, for Parallel Track. Part of this came from our link software on Windows, and part from the line or the far machine (Appendix C). These runs will be repeated once the link software is mended.

**The cost model holds with four towers.** In an earlier test we checked Eq.&nbsp;(3) with four processes, one tower each, on one computer, with every message held back for an imitated one-way delay plus random jitter. It used a small four-tower model trained on source code, whose towers each had their own output layer and added their outputs. On a real text of 400 bytes, the four processes chose the whole model's byte at all 399 scored positions in both settings tested. The median time per token was 13.94&nbsp;ms against the cost model's 13.78 (one way 5.75&nbsp;ms, jitter 2&nbsp;ms on average), and 24.87&nbsp;ms against 25.46 (one way 10.5&nbsp;ms, jitter 6&nbsp;ms): within 1&nbsp;ms in both cases. The cost model here is one tower's compute, plus the one-way delay, plus the slowest of the three incoming jitters.

<figure>
<img src="fig_pareto.svg" alt="Quality gap against time per token for every model" width="560">
<figcaption><b>Figure 4.</b> Quality against speed. Vertically, the gap to the dense model in bits per byte (Table 2; towers without links, run 1). Horizontally, the pooled median time per token on two machines in different homes (Table 3), on a log scale. The hollow marks are the dense model and the late towers run whole on one machine.</figcaption>
</figure>

**What this does not show yet.** The desktop alone runs the dense model at 6.4&nbsp;ms per token, faster than any split, and the towers at 12.3&nbsp;ms (Figure 4). These 38M models fit on one machine, and their compute per token is comparable to the network's one-way delay. What the experiment measures is the communication pattern of each way of splitting. A gain over one machine can only appear when a model is too large to run at a useful speed on one machine, and we have not run such a model. Section 7 gives a simulated estimate for larger models.

### 5.3&ensp;Q3: slow, lost and failed machines

We measure faults on tower 3 of four. The other towers work normally, except in the rows where every tower's links are lost.

#### 5.3.1&ensp;Towers trained for a perfect network

We decoded 16 windows of 512 bytes from the test split with the late towers of Section 5.1 (first run). We scored the last 256 bytes of each window (4,096 bytes) while tower 3 was faulty, and retrained nothing (Table 4).

<div class="caption"><b>Table 4.</b> The late towers of Section 5.1, trained without faults, while tower 3 is faulty. Bits per byte on 4,096 test bytes, against the same model with no fault (1.2964).</div>

| Fault | Change |
|:--|--:|
| 10% of tower 3's links lost, zeros used in their place | +0.66% |
| the same 10% replaced by the last link received | +1.19% |
| 30% replaced by the last link received | +4.71% |
| 10% of every tower's links lost, zeros used | +3.15% |
| tower 3's links always stale (two tokens late) | +33.47% |
| tower 3 failed: no links and no output share | +50.95% |

Random losses cost little, and zeros are a better stand-in than the last link received. A tower whose links always arrive a token later than trained for costs a third, presumably because the others then read each of its links at a position the model never learned to expect. A failed tower costs half. Measured on 512K test bytes, the same faults cost +1.0% for 10% of one tower's links lost, +37% for a stale tower and +64% for a failed tower in the first run. In the second run a failed tower cost +32% (Table 7).

#### 5.3.2&ensp;A spare machine takes over

With the model and windows above, tower 3's machine failed at position 300 of every window (Table 5). Before measuring, we checked that the spare's rebuild of the tower's state is exact. The rebuilt keys differ from an uninterrupted run by at most 7.6&middot;10<sup>&minus;6</sup> (the largest key is 11.1), and the values by at most 2.6&middot;10<sup>&minus;6</sup>: rounding only. The log the spare needs is the links tower 3 received from the other three towers: 2,112 numbers per token, about 2.1&nbsp;KB at 8 bits.

<div class="caption"><b>Table 5.</b> Tower 3's machine fails at position 300 of each window. Bits per byte after the failure (positions 300&ndash;511, 3,392 bytes) against the same run with no failure (1.2697), and how many of those 3,392 positions choose the same byte as with no failure.</div>

| After the failure | Change | Same byte |
|:--|--:|--:|
| decoding pauses, a spare rebuilds the tower from the logs, all four go on | +0.00% | 3,392 |
| the other three go on alone for 1 token, then the spare joins | +0.07% | 3,378 |
| &hellip; for 8 tokens | +1.60% | 3,324 |
| &hellip; for 32 tokens | +7.61% | 3,186 |
| a spare joins at once, with no logs | +2.92% | 3,248 |
| no spare: three towers to the end | +51.63% | 2,344 |

With a pause and a rebuild, every byte is the same as with no failure. For towers trained without faults, every token decoded by the remaining three costs quality, so pausing for the spare is better than going on without it. The pause is the time to detect the failure plus the time to rebuild. We did not measure detection. Rebuilding a tower over 300 earlier positions took 0.36–0.44&nbsp;s in NumPy on the desktop's CPU, and over 511 positions 1.0&nbsp;s. These figures come from one model, one failure point and 16 windows.

#### 5.3.3&ensp;Short runs with injected faults

We trained the towers for 3,000 steps with the fault injection of Section 3.5, full and mild. In the same series we also made the links smaller in three ways: links before every second layer only (55% of the link numbers), links of 32 numbers instead of 64 (50%), and links of 96 numbers before every second layer (82%). Every model's MLP is widened to keep its size at or just under 38.01M (Table 6).

<div class="caption"><b>Table 6.</b> Short runs (3,000 steps), one each, measured on the first 512K test bytes. <i>Fault-free</i> is against towers trained without faults for the same steps (1.4435 bits per byte). The other columns are against each model's own fault-free result. These are single runs, so differences of about 1% or less may be noise.</div>

| Training | Fault-free | 10% of tower 3's links lost | Tower 3 stale | Tower 3 failed | 10% of all links lost |
|:--|--:|--:|--:|--:|--:|
| no faults | &ndash; | +1.25% | +35.56% | +41.43% | +6.16% |
| full fault injection | +1.13% | &minus;0.01% | +0.71% | +6.00% | +0.08% |
| full, in the last 20% of steps only | +2.63% | +0.16% | +5.06% | +10.53% | +0.76% |
| mild fault injection | +0.47% | +0.10% | +2.08% | +9.40% | +0.66% |
| links before every second layer (55%) | +1.18% | +1.05% | +32.62% | +39.42% | +5.87% |
| links of 32 numbers (50%) | +0.94% | +1.21% | +37.85% | +42.58% | +6.10% |
| links of 96 numbers, every second layer (82%) | +0.01% | +1.00% | +31.71% | +37.36% | +5.72% |
| every second layer, full fault injection | +1.66% | &minus;0.05% | +0.46% | +4.43% | +0.10% |

Fault injection makes the towers almost indifferent to lost and stale links, and a failed tower costs 6% instead of 41%, for about 1.1% of fault-free quality. Switching the faults on only for the last 20% of the steps, when the learning rate is already small, was worse both with and without faults in the one run we made. Mild fault injection keeps most of the tolerance (a stale tower +2.1%, a failed tower +9.4%) for 0.47%. Halving the links, in either way, cost about 1%, while links of 96 numbers before every second layer cost nothing we could measure. From this we chose the recipe: mild fault injection from the first step, with the 96-number layout. These short runs did not show it to be best (its links' advantage, 0.01%, is within their noise), and the two had not been trained together.

#### 5.3.4&ensp;The recipe at full length

<div class="caption"><b>Table 7.</b> The recipe trained for 20,000 steps, two runs, against the late towers of Section 5.1 with the same seed. <i>Test</i> is bits per byte on the test split. The other columns are on the first 512K test bytes, against each model's own fault-free result.</div>

| Model | Run | Test | vs late | 10% of tower 3's links lost | Tower 3 stale | Tower 3 failed | 10% of all links lost |
|:--|--:|--:|--:|--:|--:|--:|--:|
| late | 1 | 1.2164 | &ndash; | +0.99% | +37.23% | +63.91% | +5.16% |
| late | 2 | 1.2224 | &ndash; | +0.60% | +37.13% | +31.69% | +5.03% |
| recipe | 1 | 1.2263 | +0.81% | +0.11% | +0.99% | +9.65% | +0.71% |
| recipe | 2 | 1.2261 | +0.30% | +0.09% | +0.88% | +6.29% | +0.44% |

<figure>
<img src="fig_faults.svg" alt="The cost of a stale or failed tower, with and without training for faults" width="560">
<figcaption><b>Figure 5.</b> What a stale tower and a failed tower cost, in percent of bits per byte against the same model with no fault, for towers trained without faults (grey) and with the recipe (blue). Each pair of bars is the two runs (Table 7).</figcaption>
</figure>

At full length (Table 7), the recipe costs 0.81% and 0.30% of fault-free quality, 0.56% on average, which puts it 2.0% behind the dense model of the same size (1.2262 against 1.2020). In return, a stale tower costs under 1% instead of 37%, a failed tower 6–10% instead of 32–64%, and random losses almost nothing (Figure 5). This price and this tolerance belong to the combination of fault injection and the recipe's links; we did not train either one alone at full length. The recipe's two runs end 0.02% apart, and the late towers' runs 0.5% apart. A failed tower still costs several percent, and we rely on the spare of Section 5.3.2 to cover it.

### 5.4&ensp;Q4: how many towers, and how wide

The number of towers is fixed when a model is trained; the number of machines is not, since a machine can run several towers (in Section 5.2 each machine ran two). The more towers a model has, the more machines can share it, and the more freely towers can be placed on machines of different strength. Here we measure what the number and width of towers cost (Table 8). Every model is trained with the recipe, twice, and measured with its last tower faulty.

<div class="caption"><b>Table 8.</b> Towers trained with the recipe, two runs each. Test bits per byte; the mean change against four towers and against a dense model of the same size; and the last tower stale or failed, against each model's own fault-free result (run 1 / run 2). The dense model of 80.72M is the control for eight towers of 256.</div>

| Shape | Parameters | Run 1 | Run 2 | vs four towers | vs dense of the same size | Last tower stale | Last tower failed |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 2 &times; 512 | 38.00M | 1.2284 | 1.2331 | +0.37% | +2.39% | +0.70 / +0.75% | +14.41 / +9.92% |
| 4 &times; 256 (recipe) | 38.00M | 1.2263 | 1.2261 | &ndash; | +2.01% | +0.99 / +0.88% | +9.65 / +6.29% |
| 8 &times; 128 | 38.00M | 1.2693 | 1.2686 | +3.49% | +5.57% | +0.72 / +0.60% | +3.11 / +2.94% |
| 8 &times; 256 | 80.73M | 1.2072 | 1.2095 | &minus;1.46% | +3.14% | +0.83 / +0.58% | +6.35 / +2.99% |
| dense 80M | 80.72M | 1.1758 | 1.1674 | &ndash; | &ndash; | &ndash; | &ndash; |

**At equal size.** Two towers of 512 are within 0.4% of four (+0.17% and +0.57%), but a failed tower costs them more, 10–14%: when one of two towers fails, half of the model is gone. Eight towers of 128 cost 3.5% in both runs. Each of them has a stream of only 128 and two attention heads, and the links take a larger share of the size, since every tower reads seven others. In return, a failed tower costs them only 3%. At equal size the MLP's shape also changes with the number of towers (Table 1), which is a second difference between these models.

**More towers as a larger model.** Eight towers of 256, the recipe's tower twice over, make a model of 80.73M parameters. This is how a model grows when machines are added at a fixed tower width. It beats four towers by 1.46%. Against an ordinary model of its own size, it ends 3.14% behind, where four towers were 2.01% behind theirs. So in these runs, doubling the number of towers at a fixed width widened the gap by about 1.1 points on average. The widening is clear in one run of two: the runs give 0.34 and 1.91 points, because the dense models' own runs differ by 0.6–0.7%, in opposite directions at the two sizes. The dense model of 80.7M also begins to run short of data: at the end its training loss is 1.16 bits per byte against 1.22 on the validation sample, more than twice the gap of the 38M dense model.

**Width.** At the same number of towers, the gap was smaller with wider towers: eight towers of 128 are 5.6% behind an ordinary model of their size, eight towers of 256 are 3.1% behind. But the wider towers also make a larger model, compared with a different ordinary model, so width and size are mixed here; and at equal size, two towers of 512 were no better than four of 256. We draw no general law from these runs. They leave open the question that matters for large models: the gap with many towers that are also wide, which we cannot measure on one consumer graphics card.

**Whole first and last layers.** In a towers model every machine sees the text and the chosen tokens. If the first and last layers are instead whole, ordinary layers over the full stream, they can run on the user's own machine, and the other machines receive only the stream after the first layer. That stream still carries the input; we did not test how much of the text can be recovered from it. A whole layer over a stream of 1024 has four times the weights of a layer of four towers of 256. At equal size (37.98M), the whole layers take 41.5% of the weights, and the towers' MLP between them shrinks from 916 to 450 (Table 9).

<div class="caption"><b>Table 9.</b> Whole first and last layers, two runs, against the recipe with the same seed. Faults on the first 512K test bytes, tower 3 faulty (run 1 / run 2).</div>

| Model | Run 1 | Run 2 | vs recipe | Tower 3 stale | Tower 3 failed | 10% of all links lost |
|:--|--:|--:|--:|--:|--:|--:|
| recipe | 1.2263 | 1.2261 | &ndash; | +0.99 / +0.88% | +9.65 / +6.29% | +0.71 / +0.44% |
| whole first and last layers | 1.2505 | 1.2472 | +1.85% | +0.60 / +0.64% | +4.50 / +4.89% | +0.09 / +0.09% |

Whole end layers cost 1.85% (1.97% and 1.72% in the two runs) and make the towers more tolerant of faults. The experiment cannot say whether the cost comes from the whole layers themselves or from the weights they took from the towers in between. At this price we did not adopt them.

## 6&ensp;What did not work: converting a trained model

A towers model must be trained as towers. Before training our own, we tried to turn an existing trained model into towers. We used Qwen3.5-0.8B [32], a model with a vocabulary of 248,320 tokens (word pieces), measured on 24 answers written by a larger model of the same family: 8 in English, 8 in code and 8 in Arabic.

- **Conversion with no training.** We kept every weight and gave each of four towers the other towers' parts of every layer one token late, the towers' own rule applied to an unchanged model. Bits per token rose from 2.25 to 25.0 in English, from 1.04 to 25.6 in code and from 2.76 to 26.5 in Arabic. The original's top word was kept at 0.4–1.6% of positions. That is worse than a uniform guess over the vocabulary (17.9 bits): the model was destroyed. (The same code with the delay switched off reproduced the original exactly, so the damage is the delay's alone.)
- **Predicting the missing parts.** We asked whether a tower could predict the others' current parts from what it has: its own current part and their previous ones. The best linear prediction explained only 11–15% of their variance, so there is no cheap repair.
- **Healing by further training.** We trained the converted model to imitate the original on the original's own answers, with low-rank adapters, in two stages of 2,000 steps (first two towers, then four). To make the task easier, attention stayed whole and only the MLP was split. It reached 4.10, 2.52 and 4.68 bits per token in English, code and Arabic. It kept the original's top word at 53%, 69% and 50% of positions; as a floor, the same original model in two numeric precisions agrees on 98–99%.

A trained model relies on the other parts of the same token at every layer. We tried one model, one way of converting it and light healing, so we do not claim that no conversion can work; but at the cost we could afford it did not, and we train towers from the start, where Section 5.1 shows they learn nearly as well as an ordinary model.

## 7&ensp;What it could mean for larger models: a simulation

Our measured models are small, so we also simulated larger ones. The simulator draws 20,000 decoding steps per setting. Its reference is the program our network runs today, which splits a 35-billion-parameter mixture-of-experts model (Qwen3.5-35B-A3B, of which about 3 billion parameters work on each token) by layers over two machines, and drafts several tokens per step with the model's own multi-token head. The simulator's compute per token is calibrated so that this two-machine chain reproduces its measured speed. It also uses a one-way delay of 5.75&nbsp;ms, measured between the same two homes on an earlier evening, random jitter on each link (2&nbsp;ms on average for a wired connection), an upload of 15&nbsp;Mbit/s, and messages of 4&nbsp;KB per drafted token for the whole model's stream, shared among the towers. For towers, it divides the compute evenly by the number of towers, adds a fixed 5&nbsp;ms per token for overhead, and waits for the slowest of the other towers' messages; every machine holds the output layer and chooses the token itself. A model of the 122-billion class (about 10 billion parameters active) is simulated with the compute multiplied by 3.3.

<div class="caption"><b>Table 10.</b> Simulated tokens per second for English text, over home lines (wired, 15&nbsp;Mbit/s upload). <i>Simulated, not measured</i>; it assumes the towers models exist and are as good as the ordinary ones, which no one has shown at these sizes.</div>

| Model class | Chain of 2 | Chain of 4 | 2 towers | 4 towers | 8 towers | 16 towers |
|:--|--:|--:|--:|--:|--:|--:|
| 35B (3B active) | 29.3 | 21.9 | 50.5 | 59.9 | 65.0 | &ndash; |
| 122B (10B active) | &ndash; | 10.9 | &ndash; | 31.4 | 39.3 | 44.5 |

A chain by layers gets slower with every machine; towers get faster, flattening past 4–8 towers on home lines, where the one-way delay and the slowest machine's jitter are what remain. The towers' advantage is larger for the larger model (about 3–4 times its chain of four), because more of its time is compute, which the towers divide. On a local network at 50&nbsp;Mbit/s, the simulated 122B class reached 49.5 tokens per second with 8 towers and 60.0 with 16. These figures depend on the simulator's assumptions, above all that the work divides evenly among towers with only 5&nbsp;ms of overhead. On our desktop, four towers took 1.9 times as long as the dense model of the same size (12.3 against 6.4&nbsp;ms per token), so real overheads may be larger. The figures say nothing about quality.

## 8&ensp;Discussion

**Why the delay helps.** We expected same-token links to be an upper bound for late links. They were not: they ended 0.85% and 1.19% worse, and in the first run they were behind at every evaluation point. One possible reason is that a late link gives each tower a cheap view of the other towers' states at the previous position. This resembles RWKV's token shift [24], while a same-token link gives no such view. StagFormer [10] also found that a one-token delay along the depth costs little. We have not tested this explanation; a same-token model with a token shift added would test it.

**Reliability is shared between the model and the network.** Section 5.3 suggests a division of work. The model, trained with mild fault injection, limits what happens often and briefly: a missing tower costs it 6–10% rather than 32–64% while it is missing, and, in a transport that sends links separately, a lost or late link costs it almost nothing. The network handles what is rare and long: a machine that fails is replaced by a spare, which rebuilds the tower exactly from the logs while decoding pauses or goes on with the remaining towers.

**Towers and machines.** The number of towers belongs to the trained model; the number of machines does not. A model with many towers can be spread over many weak machines or packed onto a few strong ones, and the towers of a failed machine can be run by the others, if they have the memory, until a spare arrives. What limits the number of towers is quality. In our runs, more towers at a fixed width cost more, and wider towers cost less (Section 5.4).

**Messages at larger scale.** The links grow with depth. A 60-layer model with the recipe's links sends 2,880 link numbers per tower per token, about 2.9&nbsp;KB at 8 bits or 1.4&nbsp;KB at 4 bits. In our runs, messages above about 2&nbsp;KB were slowed by our link software. The output share grows with the vocabulary: with 150,000 output words, a share is 150,000 numbers. For word vocabularies the machines would exchange their final states instead, *w* numbers per tower, and each machine would hold the whole output matrix, at a cost in memory that we have not measured. With *N* machines, each sends its message to *N*&minus;1 others, so its upload grows with *N*, and every token waits for the slowest message.

**What comes next.** Answering the open question of Section 11 needs matched pairs of towers and ordinary models from about 100 million to a billion parameters, trained on far more text than enwik8, which is beyond one consumer graphics card.

## 9&ensp;Limitations

**Scale and statistics.** Our largest model has 80.7M parameters. Every model is trained on one byte-level corpus for at most 20,000 steps (3.6 passes), and most results come from two runs per model; the short runs of Section 5.3.3 and the towers without links have one. With two runs, differences of a few tenths of a percent, such as Parallel Track's lead over our towers, cannot be resolved. At 80.7M the dense model begins to run short of data. We have not shown how the gap behaves at larger sizes, with longer training, with a word vocabulary, or with many wide towers.

**Comparisons.** Equal parameter counts are not equal compute (Section 4), and all models share one learning rate. In Section 5.4 the MLP's shape changes with the number of towers. The Parallel Track baseline is our reading of the published algorithm, at a size far below the one it was designed for, and we did not vary how often it joins its tracks. We did not run tensor parallelism or speculative decoding [17].

**The two-machine runs.** They use a NumPy runtime on CPUs, two machines, one pair of homes and one evening. The models are not matched in message precision. The chosen bytes were measured with the true text as input, not in free generation, and part of the measured delay came from our link software (Appendix C). The four-process test of Section 5.2 used an emulated line on one computer. The models are small enough that one machine runs them faster than two.

**Faults.** The faults are injected at chosen rates, not taken from traces of real home connections, and we did not measure how fast a failed machine is detected. Sections 5.3.1 and 5.3.2 use one trained model, one faulty tower and 16 windows. The whole-end-layer experiment does not separate its two possible causes.

**Privacy and integrity.** In a towers model every machine sees the text, and a machine that sends a wrong output share changes every token. Whole end layers hide the text only partly, untested. This paper does not address either problem.

## 10&ensp;Related work

**Splitting a model between machines.** Pipeline parallelism assigns consecutive layers to devices and keeps them busy with many sequences at once [13]; it raises throughput but does not shorten the time to the next token of one sequence. Systems for volunteer and home hardware split a trained model by layers. Petals [3] serves models over the internet across continents [14]. Prima.cpp [4] runs a pipelined ring with several layer windows per device on one home network. Parallax [5] and BloomBee [6] place layers across decentralised GPUs. Runners for home clusters, such as distributed-llama [15] (tensor-parallel) and exo [16] (pipeline or tensor), target machines on one local network. Speculative decoding [17] checks several drafted tokens in one pass, so it pays fewer round trips per token; it could be combined with any split, ours included. All of these take a trained model as given; we change the model so that it can be split cheaply.

**Narrow parallel streams.** Parallel Track Transformers [8] build a model from narrow tracks joined by an all-reduce every *D* layers. With eight tracks trained on 400–800B tokens, models joined every 2, 4 or 8 layers are reported competitive with dense models at 13B and 30B parameters, with a noticeable drop at 6B that is largest when the tracks are joined only every 8 layers. Delayed Tensor Parallelism [9] keeps a stream per device and reads the other devices' outputs a few modules late within the same token. Laneformer [18], a 2.3B model trained from scratch as eight lanes, shows that approach at scale. Affinity-aware sharding [19] places an existing model's heads and neurons on devices before such a split. Kraken [20], Ladder Residual [21] and partially synchronised tensor parallelism [22] reduce or overlap the communication of tensor parallelism. All of these exchange information inside every token, which suits a GPU interconnect and is expensive over the internet.

**Delay along time.** StagFormer [10] splits a model's depth into stacks. An upper stack reads the lower one only up to the previous token, so the stacks can run at the same time; two stacks of 18 layers match a 36-layer model. The Parallel Loop Transformer [23] uses a related shift between loops, and RWKV's token shift [24] mixes each position's input with the previous one's. DistriFusion [11] splits an image into patches across devices and lets each device use the other patches' activations from the previous denoising step. AsyncDiff [12] splits a diffusion model by depth in the same way. DistriFusion and AsyncDiff are the closest earlier uses of a one-step delay to take communication off the critical path. They delay along denoising steps, which change slowly, and need no retraining. Our links delay across the width of a language model, along its tokens, and the model is trained with the delay.

**Lost and slow parts.** CATS [25] trains a transformer split across wireless devices with dropped messages. ResiliNet [26] trains networks to tolerate the loss of a whole node. Decentralised mixtures of experts [27] and SWARM parallelism [28] train models over unreliable volunteer machines, tolerating missing or slow participants. LayerDrop [29] drops whole layers in training so that a model can run without them. Our fault injection does the same for lost and stale links and for a failed tower.

## 11&ensp;Conclusion

Running one language model across computers in different homes is limited by the network, and the common split by layers gets slower with every machine. We showed a model that is split by design. Its narrow towers exchange small links one token late, so a token needs one message per machine, whatever the model's depth.

At 38M parameters the towers are about 1.5% worse than an ordinary model of the same size. That is close to a model that synchronises six times per token, and the delayed links worked better than the same links used at once. Between two homes the towers were about twice as fast as a split by layers and 3.6 to 6.1 times as fast as the splits that exchange within the token, and the machines always agreed on the token. Trained with mild injected faults, they lose 6–10% instead of 32–64% while a tower is missing, and a spare can rebuild a failed tower exactly. We could not convert a model trained in the ordinary way; towers are trained as towers.

The question this work leaves open is the one that matters most: whether the quality holds, with many wide towers, at the sizes where splitting a model across homes is needed.

<div class="refs" markdown="1">

## References

1. Amazon, Alphabet and Meta. Fourth-quarter 2024 results, and third-quarter 2026 results and calls (21&ndash;29 October 2026). The totals are our sums of their reported capital expenditure for 2024 and their guidance for 2026.
2. International Energy Agency. Energy and AI. April 2025.
3. A. Borzunov et al. Petals: collaborative inference and fine-tuning of large models. ACL 2023, system demonstrations, pp. 558&ndash;568. arXiv:2209.01188.
4. Z. Li et al. Prima.cpp: fast 30&ndash;70B LLM inference on heterogeneous and low-resource home clusters. ICLR 2026. arXiv:2504.08791.
5. C. Tong et al. Parallax: efficient LLM inference service over decentralized environment. arXiv:2509.26182, 2025.
6. J. Chen et al. Distributed generative inference of LLM at internet scales with multi-dimensional communication optimization (BloomBee). arXiv:2604.21072, 2026.
7. M. Shoeybi et al. Megatron-LM: training multi-billion parameter language models using model parallelism. arXiv:1909.08053, 2019.
8. C. Wang et al. Parallel Track Transformers: enabling fast GPU inference with reduced synchronization. arXiv:2602.07306, 2026.
9. Kog. Delayed Tensor Parallelism for faster transformer inference. Blog post, 28 May 2026. blog.kog.ai.
10. D. Cutler et al. StagFormer: time staggering decoder-only transformers. COLM 2025. arXiv:2501.15665.
11. M. Li et al. DistriFusion: distributed parallel inference for high-resolution diffusion models. CVPR 2024. arXiv:2402.19481.
12. Z. Chen et al. AsyncDiff: parallelizing diffusion models by asynchronous denoising. NeurIPS 2024. arXiv:2406.06911.
13. Y. Huang et al. GPipe: efficient training of giant neural networks using pipeline parallelism. NeurIPS 2019. arXiv:1811.06965.
14. A. Borzunov et al. Distributed inference and fine-tuning of large language models over the internet. NeurIPS 2023. arXiv:2312.08361.
15. B. Tadych. Distributed Llama. Software, 2024. github.com/b4rtaz/distributed-llama.
16. exo labs. exo. Software. github.com/exo-explore/exo.
17. Y. Leviathan, M. Kalman, Y. Matias. Fast inference from transformers via speculative decoding. ICML 2023 (oral). arXiv:2211.17192.
18. Kog (M. Giraud, G. Tallec, G. Delalleau). Kog Laneformer 2B: the latency-first model behind Kog Inference Engine. Hugging Face blog, 24 June 2026; huggingface.co/kogai/laneformer-2b-it.
19. E. de Reynal. Affinity-aware sharding for delayed tensor parallelism. arXiv:2609.13846, 2026.
20. R. B. Prabhakar, H. Zhang, D. Wentzlaff. Kraken: inherently parallel transformers for efficient multi-device inference. NeurIPS 2024. arXiv:2408.07802.
21. M. Zhang et al. Ladder-residual: parallelism-aware architecture for accelerating large model inference with communication overlapping. ICML 2025. arXiv:2501.06589.
22. I. Lamprecht et al. Tensor-parallelism with partially synchronized activations. NeurIPS 2025. arXiv:2506.19645.
23. B. Wu et al. Parallel loop transformer for efficient test-time computation scaling. arXiv:2510.24824, 2025.
24. B. Peng et al. RWKV: reinventing RNNs for the transformer era. Findings of EMNLP 2023, pp. 14048&ndash;14077. arXiv:2305.13048.
25. A. Gr&auml;fe et al. Going beyond the edge: distributed inference of transformer models on ultra-low-power wireless devices. IJCAI 2026, pp. 118&ndash;126. arXiv:2605.15694.
26. A. Yousefpour et al. ResiliNet: failure-resilient inference in distributed neural networks. FL-ICML 2020 workshop. arXiv:2002.07386.
27. M. Ryabinin, A. Gusev. Towards crowdsourced training of large neural networks using decentralized mixture-of-experts. NeurIPS 2020. arXiv:2002.04013.
28. M. Ryabinin et al. SWARM parallelism: training large models can be surprisingly communication-efficient. ICML 2023. arXiv:2301.11913.
29. A. Fan, E. Grave, A. Joulin. Reducing transformer depth on demand with structured dropout. ICLR 2020. arXiv:1909.11556.
30. M. Mahoney. Large Text Compression Benchmark. mattmahoney.net/dc/text.html.
31. R. Al-Rfou et al. Character-level language modeling with deeper self-attention. AAAI 2019, pp. 3159&ndash;3166. arXiv:1808.04444.
32. Qwen Team. Qwen3.5: towards native multimodal agents. February 2026. qwen.ai/blog?id=qwen3.5; the model used, huggingface.co/Qwen/Qwen3.5-0.8B.

</div>

<div class="appendix" markdown="1">

## Appendix A&ensp;Where each result comes from

Every experiment in this paper was registered in our lab's record, with its rule and its prediction, before it ran. The code is published with the paper at github.com/deepnile-org/deepnile-research, and each script's self-test runs before any measurement.

- **Section 5.1** (lab rounds M304 and M307): `experiments/M304-enwik8.py`, one model per call. Its self-test checks the models' sizes, that towers computed side by side equal separate towers, that no model sees future bytes, that a late link arrives exactly one position late, and that a run stopped at a save point and started again draws the same data.
- **Section 5.2** (M308; the four-process test M265; Appendix B, M305 and M306, both with the M305 script): `experiments/M308-enwik8-two-machines.py`, whose self-test checks the NumPy runtime against PyTorch for every model, and that two processes choose what one process chooses; `experiments/M265-towers-demo.py`; `experiments/M305-towers-two-machines.py`.
- **Section 5.3** (M309, M312, M311, M313, M314): `experiments/M309-lost-tower.py`; `experiments/M312-takeover.py`, which checks its rebuild against an uninterrupted run before it measures; `experiments/M311-recipe.py` and `experiments/M313-recipe2.py`, whose self-tests check that no model sees future bytes, that an injected stale link is exactly one token later, and that a failed tower changes nothing in the others; `experiments/M314-recipe-long.py`, whose self-test also stops a small run at a save point, restarts it and checks that it reaches the same weights.
- **Section 5.4** (M315, M316, M317): `experiments/M315-towers-count.py`; `experiments/M304-enwik8.py dense` with `M304_W=768` and `M304_H=2821` for the dense model of 80.7M; `experiments/M317-edges.py`, whose self-test also checks that the whole layers mix every tower's part at the same position.
- **Section 6** (M264, M266, M290, M291): `experiments/M264-qwen-towers-stale.py`, `experiments/M266-predictability.py` and `experiments/M272-tp-heal.py`.
- **Section 7** (M258): `experiments/M258-towers-sim.py`.

## Appendix B&ensp;Message size, with an earlier model

In an earlier experiment on the same pair of homes (round trip 11.0–11.3&nbsp;ms that evening), we used a smaller four-tower model trained on source code. It had 8 layers and 28M parameters, and each tower had its own output layer rather than the shared output of Eq.&nbsp;(1). We varied only the size of the message (Table 11). At 1.5&nbsp;KB or less per machine per token, the towers ran at or below their cost model. They were 1.8–2.0 times faster than a dense model of similar size split by layers, whose weights were random because only its time was measured. At 2.8&nbsp;KB they ran 8–11% above their cost model, and at 5.6&nbsp;KB 29–68% above. With 8-bit links that model chose the same byte as its 32-bit version at 510–511 of 512 positions.

<div class="caption"><b>Table 11.</b> The earlier model on two machines in different homes, three runs each.</div>

| Message format | Bytes per machine per token | ms per token | Same byte as 32-bit |
|:--|--:|--:|--:|
| 32-bit float | 5,641 | 13.72, 16.99, 13.10 | 512 / 512 |
| 16-bit float | 2,825 | 11.10, 10.80, 11.01 | 511 / 512 |
| links 8-bit, output 16-bit | 1,473 | 10.10, 9.93, 10.55 | 511 / 512 |
| links and output 8-bit | 1,221 | 10.03, 9.65, 9.94 | 510 / 512 |
| links 4-bit, output 8-bit | 773 | 9.98, 9.98, 9.37 | 500 / 512 |
| split by layers (dense 512 &times; 8, random weights) | 2,061 | 18.52, 19.08, 19.02 | &ndash; |

## Appendix C&ensp;The delays above the cost model in Section 5.2

On an earlier evening on the same pair of homes, the dense model split by layers ran within about 2% of its cost model. On the evening of Section 5.2 every configuration ran above it, except the towers without links in two of their three runs, by different amounts. We then measured the round trip of single messages by size, through the same link. It took one of two values about 16&nbsp;ms apart. A third of 8-byte messages got the slow value. So did 85–92% of messages at five of six sizes between 512 and 2,000 bytes, and 42% at 1,300 bytes. Above 2&nbsp;KB the messages were also limited to about 3.6&nbsp;Mbit/s.

Part of this is our link software on Windows. Its pacer sends a short burst, and the rest of a longer message waits for the next pass of its loop, which ran on the system's 15.6&nbsp;ms timer. On a local test pair, a corrected build cut a 12&nbsp;KB message from 79.5 to 30.5&nbsp;ms. The slow value of the 0.5–2&nbsp;KB messages, however, fits within the burst, so it comes from the line or the far machine; we have not found its cause.

</div>
