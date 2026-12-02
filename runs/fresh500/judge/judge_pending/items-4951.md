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

=== ITEM id=d789088fc5987a60 ===
Gold sentences and facts:
Sentence 0: “She lost her dad and, while the grief fades a bit over the years, big events bring it roaring back in (at least that’s been my experience).
  Fact 0.0: A woman lost her dad.
  Fact 0.1: Grief fades a bit over the years.
  Fact 0.2: Big events bring grief roaring back.
  Fact 0.3: The speaker says big events bring grief roaring back, based on the speaker's own experience.
Sentence 1: In another 2014 interview, this one with "60 Minutes," he said that grief sometimes hit him "like a wave.
  Fact 1.0: He gave another interview in 2014.
  Fact 1.1: That 2014 interview was with 60 Minutes.
  Fact 1.2: He said grief sometimes hit him like a wave.

Retrieved items:
<item 1>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
While it was wonderful to have the emotional and practical support, after three months I felt that If I didn’t get out there to live as an independent person, I
would quickly lose any sense of what I was capable of. But I’m incredibly grateful for the time I had living with my parents; I know it’s a huge privilege to
have them as a safety net. I ended up writing a memoir, Inconceivable, about my journey to become a solo mum – and the complexities of being a woman in your
late 30s who has to start over and move back in with your parents. I think while we’re all embracing this contemporary feminist movement where women can create
families of their own making, we’re also realising that we need help, that parenthood can’t happen alone.”
</item 1>

<item 2>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
With my career as a photographer, I was in and out of the country a lot, spending money on rent when I wasn’t often at home – crazy when you’re in an industry
where there’s very little job security. Eventually, my parents said that maybe it was a good idea to move back home for a while so I could come and go with
minimal financial impact while I was establishing myself. I wasn’t so sure initially; I loved my freedom and struggled with the idea of falling back into
traditional parent/child roles in my late 20s. But when I started thinking about the benefits – particularly my parents’ home security systems, which are very
handy when you’ve got expensive gear – I accepted and moved back in.
</item 2>

<item 3>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Kalmus, trailed by a reporter, buzzed around the homestead like a giddy kid, hiking back and forth to a home in an eco-village near the Possibility Alliance
where he was living and working on his research. He tramped down a forest trail in bare feet, paused work for a midday dip in a shady stream and never changed
his T-shirt.

He ground his coffee with a mortar and pestle, thumbed through a book of Enneagram personality types on the porch with his son Zane and listened to Ethan’s
stories about sailing across the Atlantic in a cargo ship to avoid the carbon emissions of flying.

“I feel met by Peter,” Sarah Wilcox-Hughes said of Kalmus. “I don’t feel like there are many people prioritizing the needs of the planet as he is and we are.”

Kalmus found life in Belfast, and at the Possibility Alliance, slower, richer and more connected to the natural world.
</item 3>

<item 4>
The articles cover: Adam Grant’s advice to foster adaptability, communication and resilience rather than dictate careers, plus habits that support older adults’
cognition; Fairfield’s “Mombies,” who have raised over $170,000 for metastatic breast cancer research; Mikaela Shiffrin’s supportive skiing family and father’s
death; adult children returning home amid financial pressures; celebrity parents’ tough lessons on failure and gratitude; a bride’s choice to honor her late
father despite her stepfather’s hurt
</item 4>

<item 5>
The article explores adult children moving back in with parents amid financial and housing pressures. At 37, Alexandra returned home broke and heartbroken,
later pursued fertility treatment alone, became a solo mother, and relied on her parents after birth; she values their support but stresses the need for
independence and shared help in raising children. Tess and her husband, after selling their Perth home to travel and pursue a regional move, became stuck with
his parents amid a rental crisis. Photographer Rachel moved home to manage insecure work
</item 5>

<item 6>
Who Are Mikaela Shiffrin’s Parents? All You Need to Know About Skiing Legend’s Family (Essentially Sports, 2023-11-03T20:45:11+00:00)
It’s kind of hard to feel that anywhere else”. She even shared that she was in the middle of a sports-illustrated photoshoot when her dad had the accident.

This left her feeling immense pain every time she would see her pictures from the shoot. Without her anchor, the grief would be so immense that she couldn’t
even get out of bed, said her mother. Eileen even stated, “She was so devastated. She couldn’t stop crying”.

ADVERTISEMENT Article continues below this ad

However, Taylor, unable to see his sister reeling from the pain one day, suddenly walked over to his mom and Mikaela and told her “You can’t quit on us”. He
spoke in an interview, calling the moment his moment of “selfishness,” and said, It’s what his dad would also want and how he would’ve handled the situation.
</item 6>

<item 7>
Charlie Sheen says he is largely raising 14-year-old twins Bob and Max alone while their mother, Brooke Mueller, addresses personal issues; he calls the boys
smart and funny but worries about their screen use. After past addiction and custody difficulties, he is focusing on fatherhood and a TV return. The article
also profiles John Travolta and Liam Neeson raising children after their wives’ deaths, Kevin Federline as the primary caregiver of Britney Spears’s sons, and
Dean Cain, who chose sole
</item 7>

<item 8>
Looking for a book to read? Here are 14 tips for October (The Sydney Morning Herald, 2023-10-01T21:04:20+00:00)
Particularly family, and particularly her mother, who took her own life at 46 and about whom Davidson has been unable previously to write to her own
satisfaction. She is acutely aware that her version of the truth “can bury another’s”, but this one is hers.

Stone Yard Devotional

Charlotte Wood, Allen & Unwin, $32.99. October 3 Another reckoning with a mother’s death, this time in a novel from the sure hands of Charlotte Wood. A woman
arrives at some sort of religious community having turned her back on her husband, their life and the metropolis. What is she fleeing and what are her demons?
It’s not all peace and tranquillity in the community, which has collective crises to deal with, while her previous life won’t leave her alone. Written in a
spare prose, the consistently brilliant Wood delivers yet again. Will Murdoch help Trump again?
</item 8>

<item 9>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
LIKE WHAT YOU’RE READING? CLICK HERE FOR MORE ENTERTAINMENT NEWS

They reportedly haven't seen each other since early last year.

Dean Cain

Dean Cain has one child, a son named Christopher, 23, with ex-girlfriend Samantha Torres. The couple broke up when their child was still a toddler, and after a
bitter court battle that lasted for 18 months, they agreed to split custody in 2003.

In 2011, Cain was given sole custody, which he maintained until Christopher became an adult.

CLICK HERE TO SIGN UP FOR OUR ENTERTAINMENT NEWSLETTER

In 2014, the actor told People, "Stability-wise this is what’s best for him." Cain and Torrres agreed to the arrangement so that their son could be brought up
in one home.

He admitted it can be "difficult" to juggle everything, but said, "I’ve learned to make the decisions that put him first."
</item 9>

<item 10>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

The first four episodes of The Crown season six are officially here, but many viewers believe one scene has depicted the most devastating moment throughout the
entire series.

On 16 November, Netflix dropped the first four episodes of The Crown’s final season, followed by the last six episodes on 14 December. The latest installment
takes place between the late 1990s to mid-2000s, and includes the lead-up to Princess Diana’s fatal Paris car crash in 1997.
</item 10>

<item 11>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
It is in this scene that The Crown depicts the doting mother’s final conversation with her sons.

William, then 15, and Harry, then 12, inquire over the phone when their mother will be coming back home from Paris. “I’m coming home tomorrow, and I’m seeing
you both tomorrow night,” Diana replies in the episode, which also takes place on the same day as her fatal car crash later that evening. The boys then ask
Diana whether she plans on marrying Dodi, considering their relationship has been plastered all over the tabloids.

Diana’s poignant last words to William and Harry shown in The Crown scene

“Well, you know better than to believe the papers,” she tells William, before adding: “I’m emphatically not going to marry Dodi. To be honest, I can’t wait to
come home.”

When William sweetly asks his mother if she’s doing “okay”, Diana candidly tells her eldest son: “I’m okay. It’s just a bit mad here.
</item 11>

<item 12>
Martin Scorsese gets quizzed by his daughter on internet slang (The Independent - Life and Style, 2023-10-10T14:00:16+00:00)
“These are our personal peccadillos that you may have,” he said. “Things that you don’t want other people to know about, or just people close to you or
something like that.”

When Francesca explained to her father that the term “sneaky link” is similar to a “booty call”, the Goodfellas director’s eyes suddenly lit up. “Oh, really? We
never use that, we never saw specific people in my day,” he replied, before curtly asking his daughter in his signature Italian-American accent: “What else you
got?”

For the phrase “hits different”, his daughter fittingly used a film reference to explain what the term means to her dad. “Watching a movie in 70 mm film hits
different,” she said.

“It’s an easy one. You perceive it in a totally different way,” Scorsese responded. “It’s another perspective of the image, so to speak, and the effect the film
has on the audience.”
</item 12>

<item 13>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
“It feels like looking backwards,” he said.

Ternan, who did not join the suit, goes on to explain that losing his son – an energetic and fun-loving young man who was weeks away from graduating from UC
Santa Cruz – has forced himself to come to terms with the factors that came together to cause Charlie’s death. Ranging from the app and the dealer, to the
friends Charlie bought drugs alongside, to himself as a father. “What was my role as a parent?” Ternan asked.

A screenshot of pills being sold on Snapchat. Photograph: Courtesy

The conclusion he reached is one that looks beyond blame. With his wife, Ternan now works full time on initiatives to educate parents on the dangers of
fentanyl. He has even worked with Snap to promote awareness campaigns and find ways to make the app safer. “It’s been a very successful partnership,” Ternan
said.

Even for Neville, who is a plaintiff, going through the process of filing a lawsuit has been re-traumatizing.
</item 13>

<item 14>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
After years of getting along, some tension began to show in 2022. Spears and Federline both shared negative posts on social media about the other, which they
both deleted. Soon after, Preston and Jayden did a rare interview with ITV to discuss the situation.

While Jayden clarified that there was "no hate" involved towards anyone, he said that "it will take a lot of time and effort" to fix their relationship with
their mother. He clarified, "I 100% think this can be fixed. It's just going to take a lot of time and effort. I just want her to get better mentally. When she
gets better, I really want to see her again."

In a message directly to Spears, he said, "I love you a lot, I hope for the best for you. Maybe one day we can sit down like this and talk again."

LIKE WHAT YOU’RE READING?
</item 14>

<item 15>
Bride defended after asking mother to walk her down the aisle instead of stepfather (The Independent - Life and Style, 2023-11-27T18:21:04+00:00)
From there, things move faster but the kids were on board for things to move on.”

The mother specified that it was clear to her children that her husband “was not going to be filling the role of a dad in their lives”. She added that her
partner “was fine with that, as long as he was respected and they could work toward being a caring family”.

She continued to note that while she had a close relationship with Calla, it was “extremely tough” for her child to lose her father. She specified that while
her child has a good relationship with her stepfather, “it comes nowhere close to the bond she had with her dad”. She also shared that she continued to get
close to her daughter after she turned 12, before recalling a point in Calla’s childhood when she asked her mother to walk her down the aisle.
</item 15>

<item 16>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Parenting no longer starts and stops with our children. Nor is it confined to those who have children. In a time of unrelenting change and ever-extending life,
most of us will – at some stage – find ourselves “parenting” our own parents.

Indeed, many of us – particularly those who had families later – will find ourselves simultaneously parenting our kids and our parents. In one breath we’ll be
begging our children to swap French fries for vegetables, and in the next breath we’ll be urging our parents to exchange cake for sardines. Little wonder
today’s midlifers are known as the sandwich generation.

The relentless pace of technology – accelerated by the Covid-19 pandemic – has made everything infinitely more complicated, leaving many older (and not-so-old)
people baffled and frustrated.
</item 16>

<item 17>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
During his time in Belfast, Kalmus strummed a mandolin in a Celtic folk music group that meets at the eco-village, along with his son Zane, Wilcox-Hughes and
her daughter, Etta. He picked berries and ate fresh goat cheese and helped Ethan load hay into a neighbor’s barn.

climate scientist music group (Evan Bush / NBC News)

He spoke at the local library about climate change. He shared art, food and labor with neighbors. He saw how a community was sprouting up around the Possibility
Alliance — people willing to sacrifice the conveniences of a modern life built on fossil fuels.

He felt safer here and more energized to work.

It wasn’t about the place, but the people, he realized.

People at the center

Maine, like anywhere else, isn’t immune to climate change. But here, at least, he had people who understood his angst, who could share music and joy, who were
willing to make their own sacrifices, and who were trying to prepare their community in the way they thought was best.
</item 17>

<item 18>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
CHARLIE SHEEN'S ‘SURREAL’ TV RETURN COMES AFTER HE COMPARED DRUG, ALCOHOL ADDICTION TO ‘DEMONIC POSESSION’

Mueller's rep declined to comment on the situation to Fox News Digital.

Sheen, who also has three daughters — one with a high school sweetheart and two with ex-wife Denise Richards — called his sons "really cool, really smart and
really funny," but admitted they do have a bit of a problem "worshiping their devices."

He laughed, "Although on the flip side, when they're doing that it gives me a little time to not be dragging them all over the city. But I also feel like the
screens detract them from having other opportunities to expand their minds in other areas."

Sheen went through his own period of addiction several years ago — Richards famously took the twins in at one point when Sheen and Mueller were both deemed
incapable of caring for them.
</item 18>

<item 19>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
You just do your best at trying to live the longest you can."

Last year, Ella made a touching Father's Day post on social media for Travolta, calling him "the smartest, kindest, most generous man I know."

She added, "Just by being yourself, you have taught me the most important lessons in life. Thank you for everything you do and for being my friend. I love you
Daddy."

Liam Neeson

Liam Neeson was married to actress Natasha Richardson from 1994 until her death after a skiing accident in 2009. They had two children together, sons Micheál
and Daniel. They were 13 and 12, respectively, when their mother died.

In 2014, he told GQ that raising his sons on his own was "just still a day-to-day thing," explaining, "They’re flexing muscles and sometimes dangerous avenues,
and you think, 'F---. If Tasha was here, someone could share this.'
</item 19>

<item 20>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
The series was inspired by creator Natalie Walter’s own experience with insomnia, and her late-night Facebook chats with Steve Burge, her co-writer on Still Up.
“As part of the research for [the show] we visited a sleep clinic, which was fascinating,” she tells me. “Some evolutionary biologists think the reason humans
have different sleep patterns is that during our early history, a few members of the tribe would always be awake and vigilant during the night, and so could
protect everyone else from predators. Not that I’d be much use fighting off a woolly mammoth.”

Just like depression or anxiety, insomnia can often be triggered by something. Whether it’s a life event as monumental as becoming a new parent, or something as
commonplace as jet lag, there are any number of things that can prompt a bout of sleeplessness. The issue, explains sleep therapist Dr Lindsay Browning, is that
insomnia can often remain long after the trigger has gone.
</item 20>

<item 21>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
“Anyone with older parents should be urging them out for a walk five days a week – and when they have a companion, the walk also doubles as a social occasion,”
he explained. “If they can walk for longer than 20 minutes, even better. Our study showed that the risk of depression fell in proportion to the time spent
walking.”

As well as a daily walk, Laird recommends vitamin D and B12 supplements – both of which appear to moderate the chance of depression in older people. “Depression
matters,” he added. “Not just because it reduces quality of life, but because in older people there seems to be a link between depression and dementia which
we’re still unpacking.”

Health coach Susan Saunders found herself “parenting” her mother (who had dementia) while her own daughters were babies. “I’d advise anyone with a parent in the
early stages of dementia to investigate all the available research trials. Start by joining Dementia Research, a nationwide register that matches volunteers to
research programmes.”
</item 21>

<item 22>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
We’ve also worked out our perfect system for sharing the load; they’ll cook dinner for half the week, for example, and we’ll cook the other half, so the
division of labour has been a positive experience. Loading The most challenging aspects? They’re retired, so they’re home a lot. And I work from home, so it’s a
little tougher for me than it is for Dane, who works in an office. I get lots of invitations from my mother-in-law to join her and her friends for lunch or
coffee when I’m supposed to be working, which is probably not the worst thing to complain about. Despite our love for his parents, the anxiety Dane and I have
been feeling has increased as time’s gone by. So much so that we’ve just agreed to move into a friend’s holiday home, sight unseen, even though we’ll have to
move back in with Dane’s parents during the times the friend wants to use it, such as at Christmas.
</item 22>

<item 23>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He’s trying to build a gift economy in Belfast, in which neighbors share resources and services with no expectation of repayment. “I’m trying to role-model
post-petrol,” Hughes said. (Evan Bush / NBC News)

Kalmus, now a married father of two teenagers, is introspective, earnest and narrowly focused on climate change in both his personal and professional life. Tall
with an athletic build, a neat beard and a tangle of messy hair that has a skunklike streak of white, he can sometimes come off like an overgrown teenager: He’s
the smartest person in the room, brimming with idealism and still indignant — with a zeal many adults can no longer muster — about how life’s most annoying
systems work (like the U.S. medical system, a symptom of what he calls the “capitalist death cult”).

The changes he made weren’t enough. Kalmus wrote a book on climate change and chained himself to a Chase bank in protest of fossil fuel financing. Twice, he’s
been arrested during climate protests.
</item 23>

<item 24>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
But now, as he's preparing for a return to television and focusing so much on parenting, things seem to be looking up.

Fox News Digital takes a look at other celebrity fathers who have raised or are raising their children on their own.

John Travolta

John Travolta and Kelly Preston were married in 1991, and they had three children together: Jett, who died at 16 in 2009; Ella, 22; and Benjamin, 13. Preston
passed away in 2020 after battling breast cancer.

In 2021, Travolta appeared on Kevin Hart's interview show "Hart to Heart" and shared an intimate conversation he had with Benjamin about the loss of his mother,
recalling, "(Ben) said to me once, 'Because mom passed away, I'm afraid you're going to.' I said, 'Well, it's a very different thing.' And I went through the
differences about my longevity and her limited life."
</item 24>

<item 25>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
It’s just a bit mad here. I don’t really understand how I ended up here. Mummy just needs to make some changes to her life, that’s all. But that’s not your
problem, that’s mine.”

Before saying their goodbyes, Diana reminds William and Harry that she will be seeing them the next day - although that day never comes. “I’ll see you both
tomorrow night,” she says. “Just the three of us.”

The moment unsurprisingly tugged on the heartstrings of many viewers, who took to social media to share their thoughts on the devastating moment.

“The last phone call between Harry, William and Diana broke my heart,” one fan wrote on X, formerly known as Twitter.

“That precious phone call between Diana and her sons,” said someone else. “Don’t mind me, I’m just gonna cry in one corner.”

“The last call between Harry, William and Diana is heartbreaking,” a third user commented.
</item 25>

<item 26>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
BELFAST, Maine — How does it feel to be a climate scientist in 2023?

Let’s set the scene. Hundreds of picnickers are sprawled across a lawn speckled with colorful blankets. Yachts bob in the bay. Guitars blare, children wrestle
and dancers twirl across a concert lawn in the golden glow of a dying summer night.

It’s a picture-perfect August evening for the seaside town of Belfast’s “Summer Nights” concert series.

Off to the side, Peter Kalmus sits alone. His eyes are closed. His toes are tucked beneath his body. He’s catching an occasional side-eye from onlookers.

“When I’m meditating, I don’t feel anxious,” Kalmus later says, explaining that he strives for two hours of meditation a day to keep his climate anxiety at bay.
Otherwise, “it’s completely overwhelming.”

Many of us avoid thinking too deeply about the worst scenarios of climate change. He is fixated on them.
</item 26>

<item 27>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
And Sherri Nordlie Geerts was her mother.

Bazella emailed Geerts and they started corresponding regularly.

"I lost 39 years … There’s a lot of grieving with that." — Diane Bazella

"We were slowly getting to know each other through email," Bazella said. "She had a lot on her plate as a caregiver to her husband, so we were slowly
establishing our mother-daughter relationship."

A LIFE IN PICTURES: FROM BIRTH INTO ADULTHOOD, A FATHER TAKES HIS SON’S PHOTO EVERY DAY FOR DECADES

Finally, on Christmas Day 2021, Bazella and Geerts heard each other’s voices over the phone for the first time.

They met in person in July 2022.

Since then, they have been talking on the phone frequently, sometimes for hours at a time.

‘Same sense of humor’

During their conversations, Geerts opened up about having a baby when she was just 18 years old.
</item 27>

<item 28>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
They were accompanied by Israeli mental health expert Dr. Ofrit Shapira-Berman.

"I'm Irish, so I have a couple of beers before I go to bed and that sets me off because I don't want to think," the father said. "I wouldn't be able to sleep.
I'm eating very little. My stomach is shrunk."

A lean man to begin with, Hand said he’s lost 8 kilos — about 18 pounds — since his little girl was taken hostage.

"I had a hot dog today. I always wanted an American hot dog, and I was full after that."

He's lost interest in news amid his own pain and the ongoing pain of the entire nation of Israel.

"I'm a refugee. I have no home to go back to."

"At first it was a morbid curiosity to maybe see Emily amongst it all. And then it was just too much. I couldn't watch it anymore.
</item 28>

<item 29>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
If Tasha was here, someone could share this.' But yeah, we’re doing all right, you know?"

He said, "The thing Tasha and I really wanted to instill in them was manners. That may sound like such a basic thing, but I’ve heard so many adults say, 'Oh, my
God, your sons — they look you straight in the eye. They’re very polite and mannered.' It makes me proud. And it can get you through a lot, in a way. Just
showing respect for your fellow man."

LIAM NEESON'S ‘RETRIBUTION’ ACTION HERO ROLE LATEST IN STORIED CAREER MARKED BY LOVE AND LOSS

Neeson also admitted to "drinking too much" after losing his wife. In another 2014 interview, this one with "60 Minutes," he said that grief sometimes hit him
"like a wave. You just get this profound feeling of instability."
</item 29>

<item 30>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
You just get this profound feeling of instability." He stopped drinking altogether in 2013.

Micheál and Daniel, now 28 and 27, are both actors. Micheál took on his mother's surname of Richardson, something Neeson said was "the right thing" to do.

"I think it was a lovely homage, a nice gesture and he's, you know, he's not saddled with my last name which, I have a certain celebrity status I guess," Neeson
told Andy Cohen in 2020. "I'd hate for him to be constantly asked, 'Oh, are you Liam Neeson's son?' So, it was a lovely gesture. Natasha's family, mother and
sisters, were very touched by it, as indeed I was, too."

Kevin Federline

Kevin Federline met Britney Spears in 2004 at a nightclub, and months later they were married.
</item 30>

<item 31>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
While it was lovely to be taken care of, we all tend to regress when we’re living with our parents. It’s impossible not to feel infantilised, and there’s a real
tipping point where you start to lean into learnt helplessness. I stayed for four months before I moved out to house-sit a friend’s place. Then I launched
myself into dating to try to find a man to have a family with. After the roller-coaster of dating, I decided to start fertility treatment on my own, and by the
time it began, I’d found a stable job and was renting an apartment. When I got pregnant, I was elated but also terrified about how I would raise a kid on my
own, financially and emotionally. Luckily, after I gave birth, my parents invited me to live with them, so I moved back for the first three months of my son’s
life.
</item 31>

<item 32>
The stories explore celebrity relationships and parenting: Charlie Sheen says he is largely raising twins Bob and Max while Brooke Mueller addresses personal
issues, and other profiles highlight fathers parenting alone after separation or loss. Country stars credit commitment, communication, patience, humor, faith
and family priorities for lasting marriages. Britney Spears’ romances included Justin Timberlake and Kevin Federline, with whom she shares two sons and later
faced custody disputes. Robin Williams quit cocaine after John Belushi’s death and his son’s birth
</item 32>

<item 33>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
The season begins with Princess Diana (played by Elizabeth Debicki) whisking her sons - Prince William (played by Rufus Kampa) and Prince Harry (played by Fflyn
Edwards) - away on summer holiday to Saint-Tropez, France. After staying several days on Mohamed Al Fayed’s yacht, the boys return home to London where their
father, the then-Prince of Wales, accompanies them to Balmoral Castle to vacation with the rest of the royal family in Scotland.

In episode three, Diana’s partner Dodi Fayed (played by Khalid Abdalla) surprises her with a quick trip to Paris, France. However, the princess is keen to
return home to the United Kingdom, and is eager to speak to her sons over the phone. A mob of paparazzi following the couple delays Diana’s scheduled phone call
with William and Harry, until she’s able to catch them again later that evening.

It is in this scene that The Crown depicts the doting mother’s final conversation with her sons.
</item 33>

<item 34>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Last year, Cain told Fox News Digital that the decision to raise his son on his own "affected my career like I can't even explain. I turned down being one of,
if not the highest-paid actor on television, for a show that ended up going six years."

CLICK HERE TO GET THE FOX NEWS APP

"The contract was very attractive," he said. "But I was in the middle of a custody dispute, so I could either be a father or take that job. It took me a split
second, not even a split second."

Having a father in a child's home is something Cain called "hugely important," and he added, "I would never change what I've done in terms of being a father
versus a career."
</item 34>

<item 35>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

Charlie Sheen is speaking out about his current experience with fatherhood.

The actor claims that he is currently raising his two youngest children, 14-year-old twins Max and Bob, on his own. As he explained to People, most of his time
lately has been spent on "doing single dad stuff."

The boys' mother, Brooke Mueller, has struggled with drug addiction for several years. He said that recently she "has been trying to figure some stuff out on
her end, so she's not in the picture too much right now."
</item 35>

<item 36>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
A woman walked by and began tearing down the posters — a shocking indignity following the pain they had just shared and a visceral example of the intolerance
suffered by Israelis in the Middle East and in the United States.

The father, already deeply pained, was incensed. He shouted out angrily, while the woman moved quickly down the sidewalk. She raised a hand behind her as if to
mock the suffering father's pain.

"My daughter, she doesn't know if I was killed or kidnapped or somewhere else. She's in terror every day."

Further pain is still to come, Hand said, if and when the hostages return and find out loved ones have been killed and entire families massacred.

He's also haunted by the fear Emily has suffered since Oct. 7 and now here on what should be her joyous birthday celebration embraced by the love of their
kibbutz.
</item 36>

<item 37>
Their kids died after buying drugs on Snapchat. Now the parents are suing (The Guardian, 2023-10-18T10:00:21+00:00)
It forces her to relive horrifying moments again and again. “I don’t know what is worse, getting out and talking about it, or not talking about it,” she said.

But for her, as it does for many parents, suing Snap represents just one iron in the fire. While Mendoza works to spread awareness of the risks of fentanyl to
Spanish-speaking families, Neville travels to schools to share Alexander’s story and hosts monthly online meetings that empower young people to do peer-to-peer
youth outreach.

In doing so, she has learned that many parents and young people alike don’t know about the existence of counterfeit pills – something she desperately wishes she
had been aware of when her son was still alive. The night he died, Alexander had told his parents that he had been taking Oxycontin he got online, and that he
wanted help. Neville and her husband immediately called a rehab facility and made plans to take him there the following day, but didn’t think to take the pills
away.

“We thought we were doing everything right,” Neville said.
</item 37>

<item 38>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
“Everything is already spinning out of control,” said Sarah Wilcox-Hughes, dismayed.

Kalmus opened up to the table. He’d been procrastinating for months on finishing the research and he was running into his “psychological limitations.” He felt
he was letting the planet down.

“Anyone want to rub Peter’s shoulders as he writes?” Ethan said.

Later, Kalmus relayed a recent, gloomy conversation with a fellow scientist.

“The Amazon is probably past its tipping point,” Kalmus said. “And I can’t believe that it happened during my lifetime.”

Peter Kalmus sits with his son Zane on a porch swing at the Possibility Alliance. (Evan Bush / NBC News)

Crickets trilled. Roosters crowed. A tear dripped down Ethan’s cheek.
</item 38>

<item 39>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
It isn’t ideal, but it’s one step back towards independence. If we’d known then what we know now, we’d never have sold our home.” “It’s a shame we don’t value
multi-generational living more than we do”

Job insecurity and financial practicality encouraged Rachel Claire, a 32-year-old photographer, to move back in with her parents in 2019. “The great thing about
living with your parents when you’re an adult yourself is that you don’t take any of it for granted.” “My parents and I have always been close. When I first
moved out of home at the age of 22, my parents would always find reasons to pop by, whether it was just a quick visit after work or to fix things or mow my
lawn. I could say they struggled with becoming empty-nesters, but I think it’s more accurate to say we’ve just always enjoyed each other’s company.
</item 39>

<item 40>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
“It was heavy and very manic, and incredibly invasive. And it had a kind of pressure to it,” Debicki said in an interview with Netflix.

“At times it’s almost like an animalistic response to being pursued, by that many actors playing the press, because there’s nowhere you can go and you only have
to be in a situation like that for about a minute, before you realise this is completely unbearable.”

The first four episodes of The Crown season six are available to stream on Netflix in the US and UK.
</item 40>

<item 41>
A widowed mother was defended on Reddit after agreeing to walk her daughter Calla down the aisle and share a mother-daughter dance. Calla, whose father died
when she was young, had expressed this wish at 15 and repeated it when engaged. Her stepfather, in her life since she was 10, felt overlooked and said the
family owed him greater recognition for his contributions. Reddit commenters argued the wedding choice belonged to Calla and should honor her bond with her late
father.
</item 41>

<item 42>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
You rob them if you don't let them sit in the discomfort of the experience."

REESE WITHERSPOON AND EX JIM TOTH SETTLE DIVORCE WITH KEY STIPULATION ABOUT RAISING THEIR SON

The "Walk the Line" star remembered comforting her daughter when she was younger after she lost a basketball game – but not shying away from the lesson.

Witherspoon recalled saying, "'Yeah, I know. I know that probably feels really bad,'" but then adding, "'You know what also? Maybe you're not good at
basketball?'"

Her daughter was slightly upset in the moment, but Witherspoon continued, "It's actually really important to learn what you're not good at."

CLICK HERE TO SIGN UP FOR THE ENTERTAINMENT NEWSLETTER

Daniel Craig

James Bond star Daniel Craig shares one daughter with wife Rachel Weisz and has an older daughter from his previous marriage to Fiona Loudon.
</item 42>

<item 43>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Being social, says Laird, is as important as trying new things: “Research shows that those who are more social are also more resilient to chronic conditions and
often have a stronger immune system.”

Anyone with older parents should be urging them out for a walk five days a week Dr Eamon Laird, health and ageing researcher

Depression among the elderly is on the rise and often goes unnoticed. Gerontologists now believe that it is one of the most common psychiatric disorders among
the elderly – with half of all cases going undiagnosed. When elderly parents become depressed (many of them come from a generation not accustomed to talking
about their mental health), it can be difficult to know how to respond. But Laird’s latest report suggests that a daily walk could help. His study of more than
4,000 older adults found that as little as 20 minutes of daily walking could cut the risk of depression by up to 43%.
</item 43>

<item 44>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
He is also step-dad to Weisz’s son from a previous relationship.

But Craig’s children shouldn’t expect a pile of money when he’s gone.

In an interview with Saga Magazine in 2020, Craig said, "My philosophy is to get rid of it or give it away before you go. I don’t want to leave great sums to
the next generation."

A year later in an interview with Candis magazine, he repeated the sentiment that inheritance is "distasteful" and pondered the overall nature of wealth.

"Isn't there an old adage that if you die a rich person, you've failed? I think Andrew Carnegie gave away what in today's money would be about 11 billion
dollars, which shows how rich he was because I'll bet he kept some of it, too," he said.

DANIEL CRAIG GIVES ADVICE TO NEXT JAMES BOND

Freddie Prinze Jr.
</item 44>

<item 45>
Bride defended after asking mother to walk her down the aisle instead of stepfather (The Independent - Life and Style, 2023-11-27T18:21:04+00:00)
“And if your husband is close enough to your daughter, he could just ask her himself. It probably isn’t as personal for her as it is for him, especially if you
and your husband did not have any more children.”

“This isn’t about him and all he’s done. It’s about Calla,” another added. “She lost her dad and, while the grief fades a bit over the years, big events bring
it roaring back in (at least that’s been my experience). Her wedding is going to be bittersweet. She needs her parent (the one she’s always had and the one who
loved her dad) to ‘give her away.’”

A third wrote: “The real question here is why does your husband believe he’s more entitled to this honour of walking your daughter down the aisle, and ‘giving’
her away than YOU? You, who is her mother, who has been there through it all, who has comforted and given her a home and place to be herself, unconditionally?”
</item 45>

<item 46>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
She shares her eldest children, Ava and Deacon, with ex-husband Ryan Phillippe, and her youngest, Tennessee, with ex-husband Jim Toth.

In a recent interview on the "Good Inside with Dr. Becky" podcast, the Oscar-winner said she wants to see kids live with failure a little more.

"I see this a lot with parents – I don't know when we stopped letting our kids fail. Like I learned so much from the paper I didn't turn in or the demerits I
got, so I got detention. I was suspended from school," she recalled.

She added, "And my parents didn't say, ‘Uh, she didn't deserve that,' and take me out of school. They actually let me sit in it and feel uncomfortable. So, I
think learning from failure is actually a valuable tool that you can't take away from kids, right? You rob them if you don't let them sit in the discomfort of
the experience."
</item 46>

<item 47>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 47>

<item 48>
The article profiles celebrity parents using firm approaches to build resilience and gratitude. Arnold Schwarzenegger described burning daughter Katherine’s
shoes, throwing son Patrick’s unmade bed outside, and using a timer—and cold showers—to curb long showers; he says failure and hard work strengthen character.
Reese Witherspoon lets children experience consequences and failure, even acknowledging when her daughter may not be good at basketball. Other examples: Daniel
Craig rejects large inheritances; Freddie Prinze Jr. and Sarah Michelle Gellar
</item 48>

<item 49>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
“The last call between Harry, William and Diana is heartbreaking,” a third user commented.

In both the series and in real-life, Diana and Dodi - along with their chauffeur, Henri Paul - were killed on 31 August 1997 when their Mercedes-Benz was
pursued by paparazzi and crashed in the Pont de l’Alma tunnel in Paris. The mother of two was 36 years old.

The fatal car crash was recreated in the very first scene of season six. While the incident is not shown on-screen, a car carrying Diana and Dodi is seen
speeding past a man walking his dog, before entering the tunnel. As the vehicle’s horn blares, he calls emergency services on his cell phone.

Australian actor Elizabeth Debicki, who took over the role of Diana from Emma Corrin in season five, admitted it was “difficult to recreate” the scene -
especially with her character being hounded by the paparazzi. “It was heavy and very manic, and incredibly invasive.
</item 49>

<item 50>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
And I went through the differences about my longevity and her limited life."

JOHN TRAVOLTA HONORS LATE WIFE KELLY PRESTON ON MOTHER'S DAY WITH SWEET THROWBACK VIDEO

He continued, "I said, 'Ben, you have always loved the truth, and I'm going to tell you the truth about life. Nobody knows when they are going to go or when
they are going to stay. Your brother left at 16. Too young. Your mother left at 57. That was too young. But who's to say? I could die tomorrow. You could.
Anybody can. So let's look at it like it's part of life. You don't know exactly. You just do your best at trying to live the longest you can."
</item 50>
=== END ITEM id=d789088fc5987a60 ===

=== ITEM id=b485b3b8f29bed43 ===
Gold sentences and facts:
Sentence 0: Now, Swift has shared that she has nothing to hide in her new relationship with Kelce.
  Fact 0.0: Swift has shared that she has nothing to hide in her new relationship with Kelce.
Sentence 1: Elsewhere in the conversation with Time, the “Anti-Hero” singer said that she tries not to let the paparazzi get to her, even though so many of her outings with pals go on to make headlines.
  Fact 1.0: The conversation with Time was with Swift, the "Anti-Hero" singer.
  Fact 1.1: Swift said that she tries not to let the paparazzi get to her.
  Fact 1.2: Swift said that so many of her outings with pals go on to make headlines.

Retrieved items:
<item 1>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
The “All Too Well” singer’s interview with Time marks her first time publicly speaking out about Kelce, who she’s been romantically linked to since this summer,
when the football tight end first confessed to attempting to give her his number.

While Swift has attended a few of Kelce’s games since their relationship started, he’s also gone on to support her career. In November, he made his way to
Buenos Aires, Argentina, to attend one of her Eras Tour shows. During the concert, Swift gave a shout-out to the Chiefs player when she changed her “Karma”
lyrics to reflect their relationship. “Karma is the guy on the Chiefs, coming straight home to me,” she sang, letting out a laugh as fans in the audience
screamed in response.

After the show, the “Style” singer was seen running into Kelce’s arms and kissing him, before he whisked her away backstage.
</item 1>

<item 2>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
Elsewhere in the conversation with Time, the “Anti-Hero” singer said that she tries not to let the paparazzi get to her, even though so many of her outings with
pals go on to make headlines. “Over the years, I’ve learned I don’t have the time or bandwidth to get pressed about things that don’t matter. Yes, if I go out
to dinner, there’s going to be a whole chaotic situation outside the restaurant. But I still want to go to dinner with my friends,” she said.

She emphasised how her perspective about the media has changed over the years, adding: “Life is short. Have adventures. Me locking myself away in my house for a
lot of years - I’ll never get that time back. I’m more trusting now than I was six years ago.”

With his love life in the public eye, Kelce has also opened up about his relationship with Swift.
</item 2>

<item 3>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
She specified that she isn’t trying to hide her relationship from the public eye.

“When you say a relationship is public, that means I’m going to see him do what he loves, we’re showing up for each other, other people are there and we don’t
care,” she said. “The opposite of that is you have to go to an extreme amount of effort to make sure no one knows that you’re seeing someone. And we’re just
proud of each other.”

During the interview with Time, the Grammy winner addressed how her appearances at Kelce’s games are heavily publicised. So far, she’s attended five of Kelce’s
games, including one on 3 December, and she’s often seated in the Kelce family suite during the events.

“There’s a camera, like, a half-mile away, and you don’t know where it is, and you have no idea when the camera is putting you in the broadcast, so I don’t know
if I’m being shown 17 times or once,” she said.
</item 3>

<item 4>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
“This all started when Travis very adorably put me on blast on his podcast, which I thought was metal as hell,” she explained. “We started hanging out right
after that. So we actually had a significant amount of time that no one knew, which I’m grateful for, because we got to get to know each other.”

Swift also confirmed that when she famously first attended Kelce’s game at Arrowhead Stadium in September, she was already dating the NFL star.

“By the time I went to that first game, we were a couple. I think some people think that they saw our first date at that game? We would never be psychotic
enough to hard launch a first date,” she said.

The “Blank Space” singer also acknowledged that although her love life continues to make headlines with every Kansas City Chiefs game she attends, she’s focused
on being there for her partner. She specified that she isn’t trying to hide her relationship from the public eye.
</item 4>

<item 5>
Travis Kelce says he tried to delete his ‘nonsense’ tweets before they went viral (The Independent - Life and Style, 2023-11-25T14:50:53+00:00)
In an interview withWSJ Magazine published on 20 November, Kelce described how much he admires Swift’s skills as a musician. “I’ve never been a man of words.
Being around her, seeing how smart Taylor is, has been f***ing mind-blowing. I’m learning every day,” he explained.

Although he acknowledged the public attention his personal life has received because he’s “never dated anyone with that kind of aura around them,” Kelce
specified that he’s not letting the media affect his relationship.

“But at the same time, I’m not running away from any of it,” he said. “The scrutiny she gets, how much she has a magnifying glass on her, every single day,
paparazzi outside her house, outside every restaurant she goes to, after every flight she gets off, and she’s just living, enjoying life.

“When she acts like that I better not be the one acting all strange.”
</item 5>

<item 6>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Taylor Swift has revealed when her relationship with Travis Kelce really started.

The 33-year-old singer spoke candidly about the romance during a recent interview with Time after she was named the magazine’s 2023 Person of the Year. Speaking
to the publication, she said she connected with Kelce in July, after he confessed on his podcast that he tried and failed to give her a friendship bracelet with
his phone number on it during one of her Eras Tour shows.
</item 6>

<item 7>
Taylor Swift is Time’s Person of the Year (The Independent - Life and Style, 2023-12-06T13:55:17+00:00)
“I think some people think that they saw our first date at that game? We would never be psychotic enough to hard launch a first date,” Swift joked.

Back in April, it was revealed that Swift and British actor Joe Alwyn had broken up after six years of dating. The former couple were notoriously private, as
the Conversations with Friends star previously expressed he didn’t want to discuss their relationship because it “feeds into a weird part of the culture”.

Now, Swift has shared that she has nothing to hide in her new relationship with Kelce. “When you say a relationship is public, that means I’m going to see him
do what he loves, we’re showing up for each other, other people are there and we don’t care,” she said. “The opposite of that is you have to go to an extreme
amount of effort to make sure no one knows that you’re seeing someone. And we’re just proud of each other.”
</item 7>

<item 8>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
- Enchanted

Mahomes said he had not met Swift when asked in the postgame press conference, but he did meet her at the afterparty.

"Yea I met her. She's really cool. Good people," Mahomes said, via KSHB 41 in Kansas City. "But like Trav said, imma let them have their privacy and just keep
it moving."

Sept. 27: Kelce breaks his silence

"And they said speak now." -Speak Now

Kelce addressed Swift's attendance on his podcast, saying, "To see the slow-motion chest bumps, to see the high-fives with Mom, to see how Chiefs Kingdom was
all excited that she was there -- that s--- was absolutely hysterical. It's definitely a game I'll remember, that's for damn sure."

He is not going to speak too much more about the relationship, noting that he wants "to respect both of our lives."

"Yeah, my personal life -- that's not so personal.
</item 8>

<item 9>
Taylor Swift reveals secret start to her relationship with Travis Kelce (The Independent - Life and Style, 2023-12-06T14:23:01+00:00)
In an interview withWSJ Magazine, published on 20 November, he described how much he admires her skills as a musician. “I’ve never been a man of words. Being
around her, seeing how smart Taylor is, has been f***ing mind-blowing. I’m learning every day,” he explained.

However, he also acknowledged the heavy public attention around his private life as a result of his relationship, noting he’s “never dated anyone with that kind
of aura around them”. But, according to Kelce, he’s not letting the media affect his relationship.

“But at the same time, I’m not running away from any of it,” he said. “The scrutiny she gets, how much she has a magnifying glass on her, every single day,
paparazzi outside her house, outside every restaurant she goes to, after every flight she gets off, and she’s just living, enjoying life. When she acts like
that I better not be the one acting all strange.”
</item 9>

<item 10>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
"Yeah, my personal life -- that's not so personal. I did this to myself Jason, I know this. What's real is that you know it is my personal life. ... She's not
in the media as much as I am doing this show every single week."

Sept. 27: Jerry Jones comments on the Swift effect

Swift is getting the owners talking, too.

"It is hard to move that needle dramatically on a great feeling, a great attraction in the NFL," Jones said Wednesday on 105.3FM The Fan in Dallas. "We get a
lot of eye balls. She blew it off the charts. It is amazing. It makes you smile. But it just shows the depth of her following, especially with her core
constituency. We all, I think, felt the same way when she's sitting up there with [Travis Kelce's] mom and she's going nuts when he's playing and those hearts
are popping out everywhere.
</item 10>
=== END ITEM id=b485b3b8f29bed43 ===
