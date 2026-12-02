Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 2 items.

=== ITEM id=d0dc0467fec61a7e ===
Gold sentences and facts:
Sentence 0: “There was no attempt to remove Sam Altman from OpenAI by the co-founders of Anthropic,” said an Anthropic spokesperson, Sally Aldous.
  Fact 0.0: An Anthropic spokesperson, Sally Aldous, said there was no attempt to remove Sam Altman from OpenAI by the co-founders of Anthropic.
Sentence 1: While not trained as an AI engineer, Altman, now 38, has been seen as a Silicon Valley wunderkind since his early 20s.
  Fact 1.0: Altman is not trained as an AI engineer.
  Fact 1.1: Altman is now 38 years old.
  Fact 1.2: Altman has been seen as a Silicon Valley wunderkind since his early 20s.
Sentence 2: More important than being one of the most brilliant and impactful people our industry has ever had Sam is one of the most generous and caring people I know.
  Fact 2.0: Sam is one of the most brilliant and impactful people the industry has ever had.
  Fact 2.1: Sam is one of the most generous and caring people the speaker knows.
  Fact 2.2: Being generous and caring is more important than being brilliant and impactful.
Sentence 3: Based on the board’s language and the way these giant tech companies work, this is the prevailing theory floating around right now.
  Fact 3.0: The prevailing theory is based on the board's language.
  Fact 3.1: The prevailing theory is based on the way these giant tech companies work.
  Fact 3.2: The prevailing theory is floating around right now.

Retrieved items:
<item 1>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
Altman posted Friday on X: “i loved my time at openai. it was transformative for me personally, and hopefully the world a little bit. most of all i loved
working with such talented people. will have more to say about what’s next later.”

The Associated Press and OpenAI have a licensing and technology agreement allowing OpenAI access to part of the AP’s text archives.

Altman helped start OpenAI as a nonprofit research laboratory in 2015. But it was ChatGPT’s explosion into public consciousness that thrust Altman into the
spotlight as a face of generative AI — technology that can produce novel imagery, passages of text and other media. On a world tour this year, he was mobbed by
a crowd of adoring fans at an event in London.

He’s sat with multiple heads of state to discuss AI’s potential and perils.
</item 1>

<item 2>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Or what if, and again this is purely speculation, Altman has been secretly pursuing an internal project, perhaps at significant cost, against the advice of the
board and without the necessary safety measures that probably should accompany such research? It sounds a little wild, but firing your CEO like this is also a
little wild.

Some kind of major mismatch in the financial department could be cause for dismissal, but it’s hard to imagine what Altman could have kept from the board and
CTO that would be so damning.

There’s also the possibility that Altman was making personal investments in a way that the board disagreed with. With OpenAI poised to be a kingmaker in the
field, he would certainly be in a position of power. One would think that, as an ideologically driven person already rich beyond belief and at the head of the
world’s leading AI company, Altman would have risen beyond having to do this kind of side deal, or at the very least that scrutiny on him and those close to him
would prevent them. But one can never be sure.

4.
</item 2>

<item 3>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
He said OpenAI still has a “deep bench of technical leaders” but its next executives will have to steer it through the challenges of scaling the business and
meeting the expectations of regulators and society.

Forrester analyst Rowan Curran speculated that Altman’s departure, “while sudden,” did not likely reflect deeper business problems.

“This seems to be a case of an executive transition that was about issues with the individual in question, and not with the underlying technology or business,”
Curran said.

Altman has a number of possible next steps. Even while running OpenAI, he placed large bets on several other ambitious projects.

Among them are Helion Energy, for developing fusion reactors that could produce prodigious amounts of energy from the hydrogen in seawater, and Retro
Biosciences, which aims to add 10 years to the human lifespan using biotechnology.
</item 3>

<item 4>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
The three men and others pledged to put $US1 billion into the project, which Altman, who was 30 at the time, would help run. To get them started, they poached
Ilya Sutskever from Google. (Sutskever was one of the graduate students Google “bought” in Hinton’s auction.) Initially, Musk wanted to operate OpenAI as a
nonprofit, free from the economic incentives that were driving Google and other corporations. But by the time Google wowed the tech community with its Go stunt,
Musk was changing his mind about how it should be run. He desperately wanted OpenAI to invent something that would capture the world’s imagination and close the
gap with Google, but it wasn’t getting the job done as a nonprofit.

In late 2017, Musk hatched a plan to wrest control of the lab from Altman and the other founders and transform it into a commercial operation that would join
forces with Tesla and rely on supercomputers the car company was developing, according to four people familiar with the matter.
</item 4>

<item 5>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
He was recruited in 2014 to take lead of the startup incubator YCombinator.

“Sam is one of the smartest people I know, and understands startups better than perhaps anyone I know, including myself,” read YCombinator co-founder Paul
Graham’s 2014 announcement that Altman would become its president. Graham said at the time that Altman was “one of those rare people who manage to be both
fearsomely effective and yet fundamentally benevolent.”

OpenAI started out as a nonprofit when it launched with financial backing from Tesla CEO Elon Musk and others. Its stated aims were to “advance digital
intelligence in the way that is most likely to benefit humanity as a whole, unconstrained by a need to generate financial return.”

That changed in 2018 when it incorporated a for-profit business Open AI LP, and shifted nearly all its staff into the business, not long after releasing its
first generation of the GPT large language model for mimicking human writing.
</item 5>

<item 6>
Sam Altman ousted as OpenAI’s CEO (TechCrunch, 2023-11-17T20:41:13+00:00)
Thank you… — Eric Schmidt (@ericschmidt) November 17, 2023

OpenAI’s board of directors now consists of OpenAI’s chief scientist Ilya Sutskever; Quora CEO Adam D’Angelo; tech entrepreneur Tasha McCauley; and Helen Toner,
the director of strategy at Georgetown University’s Center for Security and Emerging Technology.

Altman’s removal comes unexpectedly, to say the least. The company just last week hosted its first developer conference, OpenAI DevDay, which Altman emceed.
Altman spoke at the Asia-Pacific Economic Cooperation conference and an Oakland, California event on Thursday. And according to The Verge and The New York
Times, citing multiple internal sources, OpenAI employees learned of Altman’s firing when it was announced publicly.

Altman has a long history steering OpenAI.
</item 6>

<item 7>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
ChatGPT-maker Open AI said Friday it has pushed out its co-founder and CEO Sam Altman after a review found he was “not consistently candid in his
communications” with the board of directors.

“The board no longer has confidence in his ability to continue leading OpenAI,” the artificial intelligence company said in a statement.

In the year since Altman catapulted ChatGPT to global fame, he has become Silicon Valley’s sought-after voice on the promise and potential dangers of artificial
intelligence and his sudden and mostly unexplained exit brought uncertainty to the industry’s future.

Mira Murati, OpenAI’s chief technology officer, will take over as interim CEO effective immediately, the company said, while it searches for a permanent
replacement.

The announcement also said another OpenAI co-founder and top executive, Greg Brockman, the board’s chairman, would step down from that role but remain at the
company, where he serves as president.
</item 7>

<item 8>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Some CEOs get a pass on things like having kids with direct reports, but not all.

Altman also has three siblings, and his younger sister Annie has publicly accused him of abuse. We have no way of evaluating these allegations, which involve
private matters.

Our read on the board’s language in dismissing Altman, however, is that it was not a legal or personal problem that provoked the action, but a professional or
business one.

We probably won’t know the full truth on this for a long time, as the characters in the drama are likely to be NDA’ed up. Per various whispers and leaks, an
all-hands meeting about the situation this afternoon didn’t produce any revelations beyond banal reassurances that the company is fine and they’ll get a fresh
CEO soon. Expect to hear a lot of rumors before we hear the real thing.
</item 8>

<item 9>
Sam Altman ousted as OpenAI’s CEO (TechCrunch, 2023-11-17T20:41:13+00:00)
Altman has a long history steering OpenAI. After co-founding the company alongside Peter Thiel, LinkedIn cofounder Reid Hoffman and others, Altman, who formerly
headed startup accelerator Y Combinator and also holds a seat on the board at Worldcoin, the ambitious cryptocurrency project, initially served as a co-chair of
OpenAI alongside Elon Musk. Musk left in 2018 to avoid a conflict of interest with Tesla.

Altman over the past several months played an active role in attempting to shape regulators’ responses to AI, appearing at U.S. congressional hearings and
meeting personally with world leaders including President Joe Biden, German Chancellor Olaf Scholz and French President Emmanuel Macron, among others, on an
international policy tour.

More important than being one of the most brilliant and impactful people our industry has ever had Sam is one of the most generous and caring people I know.
I've never met someone who has supported and lifted up more people around them than him. Couldn't be a prouder brother.
</item 9>

<item 10>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
Researchers inside OpenAI, Google and other companies thought this rapidly improving technology could be a path to AGI. But Amodei was unhappy about the
Microsoft deal because he thought it was taking OpenAI in a really commercial direction. He and other researchers went to the board to try to push Altman out,
according to five people familiar with the matter. After they failed, they left. Like DeepMind’s founders before them, they worried that their new corporate
overlords would favour commercial interests over safety.

In 2021, the group of about 15 engineers and scientists created a new lab called Anthropic. The plan was to build AI the way the effective altruists thought it
should done – with very tight controls. “There was no attempt to remove Sam Altman from OpenAI by the co-founders of Anthropic,” said an Anthropic spokesperson,
Sally Aldous.
</item 10>

<item 11>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
“Not consistently candid” is a very diplomatic way of saying Altman lied.

It’s possible that Altman — and potentially OpenAI President Greg Brockman, who stepped down as chairman simultaneously, then resigned — wanted to make a bold
move that he knew the board would not like. It’s not uncommon for these deals to be hammered out quietly in smoke- (or vape-) filled rooms and then presented as
a fait accompli, but if it was controversial enough and the board found out about these maneuvers, it could be fuel for an ouster.

But what kind of deal would be big and dangerous enough for a summary dismissal of the CEO and famous face of the company? The man was onstage two weeks ago; I
just talked with him! What could have happened since then?

Few would be shocked if Microsoft, which is deeply, deeply embedded in OpenAI as an investor and customer, is a factor here. Could Altman have been working with
— or against — OpenAI’s patron in secret?
</item 11>

<item 12>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
“The co-founders themselves came to the conclusion that they wished to depart OpenAI to start their own company, made this known to OpenAI’s leadership, and
over several weeks negotiated an exit on mutually agreeable terms.” Anthropic accepted a $US4 billion investment from Amazon and another $US2 billion from
Google two years later. The Reveal After OpenAI received another $US2 billion from Microsoft, Altman and another senior executive, Greg Brockman, visited Bill
Gates at his sprawling mansion on the shores of Lake Washington, outside Seattle. The Microsoft founder was no longer involved in the company day to day but
kept in regular touch with its executives.

Over dinner, Gates told them he doubted that large language models could work. He would stay sceptical, he said, until the technology performed a task that
required critical thinking – passing an Advanced Placement biology test, for instance. Five months later, on August 24, 2022, Altman and Brockman returned and
brought along an OpenAI researcher named Chelsea Voss.
</item 12>

<item 13>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
He’s sat with multiple heads of state to discuss AI’s potential and perils. Just Thursday, he took part in a CEO summit at the Asia-Pacific Economic Cooperation
conference in San Francisco, where OpenAI is based.

He predicted AI will prove to be “the greatest leap forward of any of the big technological revolutions we’ve had so far.” He also acknowledged the need for
guardrails, calling attention to the existential dangers future AI could pose.

Some computer scientists have criticized that focus on far-off risks as distracting from the real-world limitations and harms of current AI products. The U.S.
Federal Trade Commission has launched an investigation into whether OpenAI violated consumer protection laws by scraping public data and publishing false
information through its chatbot.
</item 13>

<item 14>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
The company said its board consists of OpenAI’s chief scientist, Ilya Sutskever, and three non-employees: Quora CEO Adam D’Angelo, tech entrepreneur Tasha
McCauley, and Helen Toner of the Georgetown Center for Security and Emerging Technology.

OpenAI’s key business partner, Microsoft, which has invested billions of dollars into the startup and helped provide the computing power to run its AI systems,
said that the transition won’t affect its relationship.

“We have a long-term partnership with OpenAI and Microsoft remains committed to Mira and their team as we bring this next era of AI to our customers,” said an
emailed Microsoft statement.

While not trained as an AI engineer, Altman, now 38, has been seen as a Silicon Valley wunderkind since his early 20s. He was recruited in 2014 to take lead of
the startup incubator YCombinator.
</item 14>

<item 15>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
But years before OpenAI’s near meltdown, there was a little-publicised but ferocious competition in Silicon Valley for control of the technology that is now
quickly reshaping the world, from how children are taught to how wars are fought. The birth of DeepMind Five years before the Napa Valley party and two before
the cat breakthrough on YouTube, Demis Hassabis, a 34-year-old neuroscientist, walked into a cocktail party at Thiel’s San Francisco town house and realised he
had hit pay dirt. There in Thiel’s living room, overlooking the city’s Palace of Fine Arts and a swan pond, was a chessboard. Hassabis had once been the
second-best player in the world in the under-14 category. “I was preparing for that meeting for a year,” Hassabis said. “I thought that would be my unique hook
in: I knew that he loved chess.”
</item 15>

<item 16>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
When Altman and others pushed back, Musk quit and said he would focus on his own AI work at Tesla. In February 2018, he announced his departure to OpenAI’s
staff on the top floor of the startup’s offices in a converted truck factory, three people who attended the meeting said. When he said that OpenAI needed to
move faster, one researcher retorted at the meeting that Musk was being reckless. Musk called the researcher a “jackass” and stormed out, taking his deep
pockets with him. OpenAI suddenly needed new financing in a hurry. Altman flew to Sun Valley for a conference and ran into Satya Nadella, Microsoft’s CEO. A
tie-up seemed natural. Altman knew Microsoft’s chief technology officer, Kevin Scott. Microsoft had bought LinkedIn from Hoffman, an OpenAI board member.
Nadella told Scott to get it done. The deal closed in 2019.
</item 16>

<item 17>
How ego and fear fuelled the rise of artificial intelligence (The Age, 2023-12-09T18:30:00+00:00)
“This is another indication that AI is progressing faster than even many experts anticipated,” Victoria Krakovna, who would soon join DeepMind as an “AI safety”
researcher, wrote in a blog post. DeepMind’s founders were increasingly worried about what Google would do with their inventions. In 2017, they tried to break
away from the company. Google responded by increasing the salaries and stock award packages of the DeepMind founders and their staff. They stayed put. The
ethics board never had a second meeting. The Breakup

Convinced that Page’s optimistic view of AI was dead wrong, and angry at his loss of DeepMind, Musk built his own lab. OpenAI was founded in late 2015, just a
few months after he met with Altman at the Rosewood hotel in Silicon Valley. Sam Altman Credit: Bloomberg Businessweek Musk pumped money into the lab, and his
former PayPal buddies – Hoffman and Thiel – came along for the ride.
</item 17>

<item 18>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
Around the same time, Musk, who had co-chaired its board with Altman, resigned from the board in a move that OpenAI said would eliminate a “potential future
conflict for Elon” due to Tesla’s work on building self-driving systems.

While OpenAI’s board has preserved its nonprofit governance structure, the startup it oversees has increasingly sought to capitalize on its technology by
tailoring its popular chatbot to business customers.

At its first developer conference last week, Altman was the main speaker showcasing a vision for a future of AI agents that could help people with a variety of
tasks. Days later, he announced the company would have to pause new subscriptions to its premium version of ChatGPT because it had exceeded capacity.

Altman’s exit “is indeed shocking as he has been the face of” generative AI technology, said Gartner analyst Arun Chandrasekaran.
</item 18>

<item 19>
Sam Altman ousted as OpenAI’s CEO (TechCrunch, 2023-11-17T20:41:13+00:00)
Couldn't be a prouder brother. — Jack Altman (@jaltma) November 17, 2023

It’s unclear what missteps Altman might’ve made helming OpenAI… at present. But they evidently relate to his relationship with OpenAI’s rather unusual board
makeup and corporate governance structure — and perhaps OpenAI’s active talks to raise substantial new capital.

As a recent piece in VentureBeat explored, OpenAI’s for-profit subsidiary, OpenAI Global, LLC, is fully controlled by OpenAI’s nonprofit. While the for-profit
subsidiary is permitted to commercialize its tech, it’s subject to the nonprofit’s mission: attaining artificial general intelligence (AGI), or AI that can — as
OpenAI defines it — “outperform humans at most economically valuable work.”

The nonprofit OpenAI’s board has the power to both determine when the company has achieved AGI and exclude this AGI from IP licenses and other commercial terms,
including with Microsoft, one of OpenAI’s biggest investors and a steadfast integrator of OpenAI’s various technologies.
</item 19>

<item 20>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
In perhaps the most unexpected tech news of the year, billionaire and AI evangelist Sam Altman has been ejected from his CEO role at OpenAI by the company’s
board after an apparent vote of no confidence. Its exact wording in a release issued this afternoon: Altman’s “departure follows a deliberative review process
by the board, which concluded that he was not consistently candid in his communications with the board, hindering its ability to exercise its responsibilities.”

What the hell is happening at the most hyped company in the world?! Here are some totally speculative theories that occurred to us and others around the web.

1. Did Altman circumvent the board in a major deal?

Based on the board’s language and the way these giant tech companies work, this is the prevailing theory floating around right now. “Not consistently candid” is
a very diplomatic way of saying Altman lied.
</item 20>
=== END ITEM id=d0dc0467fec61a7e ===

=== ITEM id=ca4c5aebc3cdf702 ===
Gold sentences and facts:
Sentence 0: “Even with those tools, some of the businesses selling on Amazon might still choose to set prices that aren’t competitive,” Zapolsky said.
  Fact 0.0: Zapolsky said that even with those tools, some businesses selling on Amazon might still choose to set prices that aren't competitive.
Sentence 1: The second-gen AirPods are down to $80 at Amazon and Target, which isn’t an all-time low but comes in roughly $20 below the pair’s usual street price in recent months.
  Fact 1.0: The second-gen AirPods are down to $80 at Amazon.
  Fact 1.1: The second-gen AirPods are down to $80 at Target.
  Fact 1.2: The $80 price isn't an all-time low.
  Fact 1.3: The $80 price is roughly $20 below the second-gen AirPods' usual street price in recent months.

Retrieved items:
<item 1>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
AirPod Black Friday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon, Target, Best Buy. They’ve gone or as low as $189 recently, so this is within a dollar of that price.
Other than the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to
pairing well with Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the
previous generation Pros. The Lightning version is on sale for $169 at Walmart and $185 at Verizon.
</item 1>

<item 2>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
The Lightning version is on sale for $169 at Walmart.

Read our full review of the Apple AirPods Pro (2nd Generation)

AirPods Max

The over-ear AirPods Max are normally far too expensive for us to recommend. But now they're down to $450, which is a new low price and $30 cheaper than Prime
Day in October. You can get the deal at Amazon or Best Buy. They're $519 at B&H Photo. They are well-designed, comfortable, and implement all of the helpful
Siri integrations. We also like the great noise cancellation and Spatial Audio. While they’re a little heavy, the fit is still comfortable and the on-device
controls, while unique, are simple and “a joy to use.”

Here's our full review of the AirPods Max.

AirPods (3rd gen)

The third generation AirPods with the Lightning charging case are down to $140 at Amazon and Target.
</item 2>

<item 3>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
Not everyone will find the wider earpieces comfortable either.

Apple AirPods (2nd Gen)

The second-gen AirPods are down to $80 at Amazon and Target, which isn’t an all-time low but comes in roughly $20 below the pair’s usual street price in recent
months. These are Apple’s entry-level wireless earbuds, having launched way back in 2019. They’re a bit tougher to recommend these days, as their
one-size-fits-all design won’t fit everyone and you can get better sound quality even at this discounted rate. But if you prefer an open design that doesn’t
completely seal off your ear canal or just want the typical AirPods conveniences for as cheap as possible, this is at least a more acceptable price.

Apple AirPods Max

Apple’s top-of-the-line headphones, the AirPods Max, are discounted to $450 at Amazon and Best Buy. That’s $20 more than the lowest price we’ve seen but about
$30 below the pair’s usual street price.
</item 3>

<item 4>
The best Apple Cyber Monday deals of 2023: Save on AirPods, iPads, Apple Watches and more (Engadget, 2023-11-27T10:00:30+00:00)
These are the best Cyber Monday Apple deals for 2023.

AirPod Cyber Monday deals

AirPods Pro (2nd gen, USB-C)

When Apple announced the new iPhone 15 and its conversion to USB-C charging, the company also revealed the second generation AirPods Pro with the same
connector. That version has dropped to $190 at Amazon and Target. They’ve gone or as low as $189 recently, so this is within a dollar of that price. Other than
the port, the hardware hasn’t changed so you’re still getting the earbuds we named the best pick for iPhone users in our guide. In addition to pairing well with
Apple’s handsets, the buds also offer one of the best transparency modes on the market along with solid ANC and richer fuller sound than the previous generation
Pros. The Lightning version is on sale for $169 at Walmart.
</item 4>

<item 5>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Effective active noise cancellation (ANC), a superb transparency mode and a pleasingly warm sound profile help as well, as does a new "adaptive audio" mode that
can adjust the earphones' noise control settings based on your surroundings. That said, their battery life is just average at six-ish hours per charge, and you
really have to use an iPhone to get anything out of them.

We gave the Lightning-based version of the second-generation AirPods Pro a review score of 88 last year; this new iteration is almost identical, only it comes
with a USB-C charging case and has a higher IP54 dust-resistance rating. If you don't care about the updated charging port, note that the older Lightning
version will be on sale for $169 at Walmart on November 22.

Apple AirPods (3rd Gen)

The third-gen Apple AirPods are back down to $140 at Amazon and Best Buy, matching the lowest price we've seen.
</item 5>

<item 6>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Plus, when paired with Apple’s Vision Pro headset, they support lossless audio.

During Black Friday, we saw steep discounts on both versions of the latest AirPods Pro, with retailers taking up to $60 off. However, these deals have since
disappeared, and you can only buy the AirPods Pro without USB-C for $189.99 in-store from the Micro Center. The second best discount is available at B&H Photo,
where anybody can order the 2022 buds without USB-C for $229 ($20 off). The buds with USB-C support, meanwhile, are only $3 off at $237 from Amazon, Walmart,
and B&H Photo— though Best Buy’s Plus and Total members can save $12.50.

AirPods (second-gen) deals

Alternatively, you can buy a pair of the second-gen AirPods with a wired charging case.
</item 6>

<item 7>
The best Apple Black Friday deals on iPads, AirPods, Apple Watches and more (Engadget, 2023-11-24T09:30:32+00:00)
The Lightning version is on sale for $169 at Walmart and $185 at Verizon.

Read our full review of the Apple AirPods Pro (2nd Generation)

AirPods Max

The over-ear AirPods Max are normally far too expensive for us to recommend. But now they're down to $450, which is a new low price and $30 cheaper than Prime
Day in October. Get the deal at Amazon or Best Buy. They're $519 at B&H Photo. They are well-designed, comfortable, and implement all of the helpful Siri
integrations. We also like the great noise cancellation and Spatial Audio. While they’re a little heavy, the fit is still comfortable and the on-device
controls, while unique, are simple and “a joy to use.”

AirPods (3rd gen)

The third generation AirPods with the Lightning charging case are down to $140 at Amazon, Target and Best Buy.
</item 7>

<item 8>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Typically, the wireless earbuds have retailed between $10 and $20 higher over the past few months. We gave these AirPods a review score of 88 back in 2021: You
can get better-sounding and more featured earbuds for much less, but if you're an iPhone owner who hates the feeling of traditional in-ear headphones, it might
suit you well. It has a mostly balanced sound despite its unsealed design, and it gets the usual AirPods conveniences like hands-free Siri, Find My device
tracking and quick pairing with other Apple gadgets. Just don't expect much in the way of deep bass or noise cancellation, as is the case with all earbuds with
an "open" design.

Apple iPad Air

The iPad Air M1 is back down to a record low of $500 right now ahead of Black Friday. All color options are discounted.
</item 8>

<item 9>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Their sound quality isn’t quite up to par with newer models, however, they remain the cheapest Apple earbuds on the market and continue to pair seamlessly with
a range of Apple products thanks to their built-in H1 chip. The entry-level AirPods normally retail for $129, but you can currently get them for $99 at Amazon
and Walmart.

The second-gen AirPods are a lot harder to get ahold of with a MagSafe charging case, however, unless you’re shopping for a used or refurbished pair of earbuds.
Luckily, though, you can still buy them in new condition at Adorama for $119.99 ($30 off).

AirPods (third-gen) deals

Last on Apple’s wireless earbuds block are the third-gen AirPods, which represent the latest iteration of the base model.
</item 9>

<item 10>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
A recent update added an “Adaptive Audio” mode that dynamically blends its ANC and transparency modes based on your surroundings, while the new USB-C model
comes with improved dust resistance alongside the new charging port. That said, you really need to be committed to the Apple ecosystem to get the most out of
this, and the six-hour battery life is just OK. We gave the AirPods Pro a score of 88 last year.

Apple AirPods (2nd Gen)

Apple AirPods (2nd Gen) $89 $129 Save $40 See at Amazon

Apple’s second-gen AirPods, meanwhile, are back down to $89. That’s $10 off their usual street price. We can’t broadly recommend the base AirPods to most people
these days, as their one-size-fits-all design won’t work for everyone and there are better-sounding options for the money.
</item 10>
=== END ITEM id=ca4c5aebc3cdf702 ===
