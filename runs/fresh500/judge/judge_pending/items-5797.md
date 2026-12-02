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

=== ITEM id=fe2c3d503c56d4d4 ===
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
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

Charlie Sheen is speaking out about his current experience with fatherhood.

The actor claims that he is currently raising his two youngest children, 14-year-old twins Max and Bob, on his own. As he explained to People, most of his time
lately has been spent on "doing single dad stuff."

The boys' mother, Brooke Mueller, has struggled with drug addiction for several years. He said that recently she "has been trying to figure some stuff out on
her end, so she's not in the picture too much right now."
</item 1>

<item 2>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
While it was wonderful to have the emotional and practical support, after three months I felt that If I didn’t get out there to live as an independent person, I
would quickly lose any sense of what I was capable of. But I’m incredibly grateful for the time I had living with my parents; I know it’s a huge privilege to
have them as a safety net. I ended up writing a memoir, Inconceivable, about my journey to become a solo mum – and the complexities of being a woman in your
late 30s who has to start over and move back in with your parents. I think while we’re all embracing this contemporary feminist movement where women can create
families of their own making, we’re also realising that we need help, that parenthood can’t happen alone.”
</item 2>

<item 3>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
And I went through the differences about my longevity and her limited life."

JOHN TRAVOLTA HONORS LATE WIFE KELLY PRESTON ON MOTHER'S DAY WITH SWEET THROWBACK VIDEO

He continued, "I said, 'Ben, you have always loved the truth, and I'm going to tell you the truth about life. Nobody knows when they are going to go or when
they are going to stay. Your brother left at 16. Too young. Your mother left at 57. That was too young. But who's to say? I could die tomorrow. You could.
Anybody can. So let's look at it like it's part of life. You don't know exactly. You just do your best at trying to live the longest you can."
</item 3>

<item 4>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Being social, says Laird, is as important as trying new things: “Research shows that those who are more social are also more resilient to chronic conditions and
often have a stronger immune system.”

Anyone with older parents should be urging them out for a walk five days a week Dr Eamon Laird, health and ageing researcher

Depression among the elderly is on the rise and often goes unnoticed. Gerontologists now believe that it is one of the most common psychiatric disorders among
the elderly – with half of all cases going undiagnosed. When elderly parents become depressed (many of them come from a generation not accustomed to talking
about their mental health), it can be difficult to know how to respond. But Laird’s latest report suggests that a daily walk could help. His study of more than
4,000 older adults found that as little as 20 minutes of daily walking could cut the risk of depression by up to 43%.
</item 4>

<item 5>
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
</item 5>

<item 6>
Sleepy tea, counting backwards and dense earplugs: Inside the lives of insomniacs (The Independent - Life and Style, 2023-10-01T08:55:56+00:00)
The series was inspired by creator Natalie Walter’s own experience with insomnia, and her late-night Facebook chats with Steve Burge, her co-writer on Still Up.
“As part of the research for [the show] we visited a sleep clinic, which was fascinating,” she tells me. “Some evolutionary biologists think the reason humans
have different sleep patterns is that during our early history, a few members of the tribe would always be awake and vigilant during the night, and so could
protect everyone else from predators. Not that I’d be much use fighting off a woolly mammoth.”

Just like depression or anxiety, insomnia can often be triggered by something. Whether it’s a life event as monumental as becoming a new parent, or something as
commonplace as jet lag, there are any number of things that can prompt a bout of sleeplessness. The issue, explains sleep therapist Dr Lindsay Browning, is that
insomnia can often remain long after the trigger has gone.
</item 6>

<item 7>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
The study authors concluded that digital engagement – whatever the device – protects the brain. These findings reflect earlier studies that discovered that
older people who made active use of technology were less likely to get dementia.

Dr Eamon Laird, researcher in health and ageing at Limerick university, agrees that we should be encouraging older parents to try new things. And the further
out of their comfort zone they feel, the better. “It’s always good to keep the mind active and fresh,” he told me. “New challenges can help build and maintain
new brain connections and can be good for brain and overall health.”

If older people use technology to keep in touch with extended family and friends, that’s a double whammy. When my 84-year-old mother recently joined Instagram,
she not only expanded her grey matter but she also found an effective means of staying in touch with her grandchildren.
</item 7>

<item 8>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
She shares her eldest children, Ava and Deacon, with ex-husband Ryan Phillippe, and her youngest, Tennessee, with ex-husband Jim Toth.

In a recent interview on the "Good Inside with Dr. Becky" podcast, the Oscar-winner said she wants to see kids live with failure a little more.

"I see this a lot with parents – I don't know when we stopped letting our kids fail. Like I learned so much from the paper I didn't turn in or the demerits I
got, so I got detention. I was suspended from school," she recalled.

She added, "And my parents didn't say, ‘Uh, she didn't deserve that,' and take me out of school. They actually let me sit in it and feel uncomfortable. So, I
think learning from failure is actually a valuable tool that you can't take away from kids, right? You rob them if you don't let them sit in the discomfort of
the experience."
</item 8>

<item 9>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
While it was lovely to be taken care of, we all tend to regress when we’re living with our parents. It’s impossible not to feel infantilised, and there’s a real
tipping point where you start to lean into learnt helplessness. I stayed for four months before I moved out to house-sit a friend’s place. Then I launched
myself into dating to try to find a man to have a family with. After the roller-coaster of dating, I decided to start fertility treatment on my own, and by the
time it began, I’d found a stable job and was renting an apartment. When I got pregnant, I was elated but also terrified about how I would raise a kid on my
own, financially and emotionally. Luckily, after I gave birth, my parents invited me to live with them, so I moved back for the first three months of my son’s
life.
</item 9>

<item 10>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He’s trying to build a gift economy in Belfast, in which neighbors share resources and services with no expectation of repayment. “I’m trying to role-model
post-petrol,” Hughes said. (Evan Bush / NBC News)

Kalmus, now a married father of two teenagers, is introspective, earnest and narrowly focused on climate change in both his personal and professional life. Tall
with an athletic build, a neat beard and a tangle of messy hair that has a skunklike streak of white, he can sometimes come off like an overgrown teenager: He’s
the smartest person in the room, brimming with idealism and still indignant — with a zeal many adults can no longer muster — about how life’s most annoying
systems work (like the U.S. medical system, a symptom of what he calls the “capitalist death cult”).

The changes he made weren’t enough. Kalmus wrote a book on climate change and chained himself to a Chase bank in protest of fossil fuel financing. Twice, he’s
been arrested during climate protests.
</item 10>

<item 11>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
They were accompanied by Israeli mental health expert Dr. Ofrit Shapira-Berman.

"I'm Irish, so I have a couple of beers before I go to bed and that sets me off because I don't want to think," the father said. "I wouldn't be able to sleep.
I'm eating very little. My stomach is shrunk."

A lean man to begin with, Hand said he’s lost 8 kilos — about 18 pounds — since his little girl was taken hostage.

"I had a hot dog today. I always wanted an American hot dog, and I was full after that."

He's lost interest in news amid his own pain and the ongoing pain of the entire nation of Israel.

"I'm a refugee. I have no home to go back to."

"At first it was a morbid curiosity to maybe see Emily amongst it all. And then it was just too much. I couldn't watch it anymore.
</item 11>

<item 12>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
“Everything is already spinning out of control,” said Sarah Wilcox-Hughes, dismayed.

Kalmus opened up to the table. He’d been procrastinating for months on finishing the research and he was running into his “psychological limitations.” He felt
he was letting the planet down.

“Anyone want to rub Peter’s shoulders as he writes?” Ethan said.

Later, Kalmus relayed a recent, gloomy conversation with a fellow scientist.

“The Amazon is probably past its tipping point,” Kalmus said. “And I can’t believe that it happened during my lifetime.”

Peter Kalmus sits with his son Zane on a porch swing at the Possibility Alliance. (Evan Bush / NBC News)

Crickets trilled. Roosters crowed. A tear dripped down Ethan’s cheek.
</item 12>

<item 13>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
In a recent interview with People while promoting his new book, he recalled a moment when his eldest daughter, Katherine, brought over her 3-year-old daughter,
Lyla, and saw the lesson he passed down.

"Katherine comes over with Lyla, and she says, 'Lyla, I told you already not to put the shoes there. Keep your shoes on, or you put them away, but you don't
leave them there by the stand in front of the fireplace because you know what Daddy did? When I left my shoes there twice? The third time, he burned them in
front of me and I cried,'" he said.

Schwarzenegger said the story was "absolutely" true, and he took pride in knowing that Katherine "uses the same methods, which she cried over, and she
complained about" with Lyla as well as her other daughter, Eloise, both of whom she shares with husband Chris Pratt.
</item 13>

<item 14>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
We’ve also worked out our perfect system for sharing the load; they’ll cook dinner for half the week, for example, and we’ll cook the other half, so the
division of labour has been a positive experience. Loading The most challenging aspects? They’re retired, so they’re home a lot. And I work from home, so it’s a
little tougher for me than it is for Dane, who works in an office. I get lots of invitations from my mother-in-law to join her and her friends for lunch or
coffee when I’m supposed to be working, which is probably not the worst thing to complain about. Despite our love for his parents, the anxiety Dane and I have
been feeling has increased as time’s gone by. So much so that we’ve just agreed to move into a friend’s holiday home, sight unseen, even though we’ll have to
move back in with Dane’s parents during the times the friend wants to use it, such as at Christmas.
</item 14>

<item 15>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
“It was heavy and very manic, and incredibly invasive. And it had a kind of pressure to it,” Debicki said in an interview with Netflix.

“At times it’s almost like an animalistic response to being pursued, by that many actors playing the press, because there’s nowhere you can go and you only have
to be in a situation like that for about a minute, before you realise this is completely unbearable.”

The first four episodes of The Crown season six are available to stream on Netflix in the US and UK.
</item 15>

<item 16>
Bride defended after asking mother to walk her down the aisle instead of stepfather (The Independent - Life and Style, 2023-11-27T18:21:04+00:00)
“And if your husband is close enough to your daughter, he could just ask her himself. It probably isn’t as personal for her as it is for him, especially if you
and your husband did not have any more children.”

“This isn’t about him and all he’s done. It’s about Calla,” another added. “She lost her dad and, while the grief fades a bit over the years, big events bring
it roaring back in (at least that’s been my experience). Her wedding is going to be bittersweet. She needs her parent (the one she’s always had and the one who
loved her dad) to ‘give her away.’”

A third wrote: “The real question here is why does your husband believe he’s more entitled to this honour of walking your daughter down the aisle, and ‘giving’
her away than YOU? You, who is her mother, who has been there through it all, who has comforted and given her a home and place to be herself, unconditionally?”
</item 16>

<item 17>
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
</item 17>

<item 18>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Perhaps we should think of it as self-parenting.

Good groups for elders

Age UK has a database of social activities and groups for older folk

The Walking Football Association keeps keen amateur footballers playing long into their 50s and 60s

Action for Elders offers social and exercise programmes

The Centre for Ageing Better provides information on working and living as an older person

u3a, a charity collective, provides local opportunities for people no longer in work to acquire new skills and knowledge

Annabel Streets is the co-author of The Age-Well Project: Easy Ways to a Longer, Healthier, Happier Life (Piatkus) and co-founder of The Age-Well Project
</item 18>

<item 19>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
It is in this scene that The Crown depicts the doting mother’s final conversation with her sons.

William, then 15, and Harry, then 12, inquire over the phone when their mother will be coming back home from Paris. “I’m coming home tomorrow, and I’m seeing
you both tomorrow night,” Diana replies in the episode, which also takes place on the same day as her fatal car crash later that evening. The boys then ask
Diana whether she plans on marrying Dodi, considering their relationship has been plastered all over the tabloids.

Diana’s poignant last words to William and Harry shown in The Crown scene

“Well, you know better than to believe the papers,” she tells William, before adding: “I’m emphatically not going to marry Dodi. To be honest, I can’t wait to
come home.”

When William sweetly asks his mother if she’s doing “okay”, Diana candidly tells her eldest son: “I’m okay. It’s just a bit mad here.
</item 19>

<item 20>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
It’s just a bit mad here. I don’t really understand how I ended up here. Mummy just needs to make some changes to her life, that’s all. But that’s not your
problem, that’s mine.”

Before saying their goodbyes, Diana reminds William and Harry that she will be seeing them the next day - although that day never comes. “I’ll see you both
tomorrow night,” she says. “Just the three of us.”

The moment unsurprisingly tugged on the heartstrings of many viewers, who took to social media to share their thoughts on the devastating moment.

“The last phone call between Harry, William and Diana broke my heart,” one fan wrote on X, formerly known as Twitter.

“That precious phone call between Diana and her sons,” said someone else. “Don’t mind me, I’m just gonna cry in one corner.”

“The last call between Harry, William and Diana is heartbreaking,” a third user commented.
</item 20>

<item 21>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
It isn’t ideal, but it’s one step back towards independence. If we’d known then what we know now, we’d never have sold our home.” “It’s a shame we don’t value
multi-generational living more than we do”

Job insecurity and financial practicality encouraged Rachel Claire, a 32-year-old photographer, to move back in with her parents in 2019. “The great thing about
living with your parents when you’re an adult yourself is that you don’t take any of it for granted.” “My parents and I have always been close. When I first
moved out of home at the age of 22, my parents would always find reasons to pop by, whether it was just a quick visit after work or to fix things or mow my
lawn. I could say they struggled with becoming empty-nesters, but I think it’s more accurate to say we’ve just always enjoyed each other’s company.
</item 21>

<item 22>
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
</item 22>

<item 23>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
You just get this profound feeling of instability." He stopped drinking altogether in 2013.

Micheál and Daniel, now 28 and 27, are both actors. Micheál took on his mother's surname of Richardson, something Neeson said was "the right thing" to do.

"I think it was a lovely homage, a nice gesture and he's, you know, he's not saddled with my last name which, I have a certain celebrity status I guess," Neeson
told Andy Cohen in 2020. "I'd hate for him to be constantly asked, 'Oh, are you Liam Neeson's son?' So, it was a lovely gesture. Natasha's family, mother and
sisters, were very touched by it, as indeed I was, too."

Kevin Federline

Kevin Federline met Britney Spears in 2004 at a nightclub, and months later they were married.
</item 23>

<item 24>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Parenting no longer starts and stops with our children. Nor is it confined to those who have children. In a time of unrelenting change and ever-extending life,
most of us will – at some stage – find ourselves “parenting” our own parents.

Indeed, many of us – particularly those who had families later – will find ourselves simultaneously parenting our kids and our parents. In one breath we’ll be
begging our children to swap French fries for vegetables, and in the next breath we’ll be urging our parents to exchange cake for sardines. Little wonder
today’s midlifers are known as the sandwich generation.

The relentless pace of technology – accelerated by the Covid-19 pandemic – has made everything infinitely more complicated, leaving many older (and not-so-old)
people baffled and frustrated.
</item 24>

<item 25>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
A Harvard study shares that optimism reduces the risk of dying prematurely — from overcoming trauma, making the most of your opportunities to overall life
satisfaction, positivity makes a difference."

WASHINGTON PASTOR ACKNOWLEDGES THE PAIN OF PUTDOWNS AGAINST THE CHRISTIAN FAITH: ‘ASK GOD FOR COURAGE’

The pastor said he wrote his most recent book, "The Power of the Second Thought," to help people gain habits to strengthen their mental health.

Bradley graduated from Dartmouth College and was playing professional soccer when he became ill — something that took 10 years to fully recover from. He said
finding hope during that time was challenging but is how he changes his "hopeless first thoughts."

"I didn't have a roadmap for finding hope or the tools to handle the intensity of my loss and pain," he said.

FAITH DILEMMA IN FOCUS: ‘IT’S SUNDAY AND I HAVEN'T GONE TO CHURCH — WHAT DO I DO?'
</item 25>

<item 26>
Bride defended after asking mother to walk her down the aisle instead of stepfather (The Independent - Life and Style, 2023-11-27T18:21:04+00:00)
From there, things move faster but the kids were on board for things to move on.”

The mother specified that it was clear to her children that her husband “was not going to be filling the role of a dad in their lives”. She added that her
partner “was fine with that, as long as he was respected and they could work toward being a caring family”.

She continued to note that while she had a close relationship with Calla, it was “extremely tough” for her child to lose her father. She specified that while
her child has a good relationship with her stepfather, “it comes nowhere close to the bond she had with her dad”. She also shared that she continued to get
close to her daughter after she turned 12, before recalling a point in Calla’s childhood when she asked her mother to walk her down the aisle.
</item 26>

<item 27>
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
</item 27>

<item 28>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
After years of getting along, some tension began to show in 2022. Spears and Federline both shared negative posts on social media about the other, which they
both deleted. Soon after, Preston and Jayden did a rare interview with ITV to discuss the situation.

While Jayden clarified that there was "no hate" involved towards anyone, he said that "it will take a lot of time and effort" to fix their relationship with
their mother. He clarified, "I 100% think this can be fixed. It's just going to take a lot of time and effort. I just want her to get better mentally. When she
gets better, I really want to see her again."

In a message directly to Spears, he said, "I love you a lot, I hope for the best for you. Maybe one day we can sit down like this and talk again."

LIKE WHAT YOU’RE READING?
</item 28>

<item 29>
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
</item 29>

<item 30>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
The searing temperatures killed a dogwood tree in his front yard. His productivity slowed — he couldn’t focus on science.

Kalmus had dreamed of making a life in the Pacific Northwest, which he felt might be buffered from the worst of climate change. That same year, a heat wave —
considered nearly impossible if not for the influence of climate change — seared the region for three days, killing hundreds of people, buckling roadways and
sending overheated baby birds jumping from their nests and to their deaths.

“That’s when I realized that no place was safe,” Kalmus said. His family relocated to North Carolina, for his wife Sharon’s work, but the experience planted a
seed:

If he couldn’t stop climate change and he couldn’t avoid it, could he at least find a better way to survive it?

Life at the homestead

Kalmus knew what would not work.

“I very quickly eliminated the idea of being a prepper — you know, hoarding beans and ammunition,” he said.
</item 30>

<item 31>
Martin Scorsese gets quizzed by his daughter on internet slang (The Independent - Life and Style, 2023-10-10T14:00:16+00:00)
This isn’t the first time Scorsese has made a special appearance in one of his daughter’s TikTok videos. In April 2021, Francesca went viral when she asked her
father to identify “feminine products”, such as an eyelash curler, bobby pins, a hair donut and nipple pasties.
</item 31>

<item 32>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
CHARLIE SHEEN'S ‘SURREAL’ TV RETURN COMES AFTER HE COMPARED DRUG, ALCOHOL ADDICTION TO ‘DEMONIC POSESSION’

Mueller's rep declined to comment on the situation to Fox News Digital.

Sheen, who also has three daughters — one with a high school sweetheart and two with ex-wife Denise Richards — called his sons "really cool, really smart and
really funny," but admitted they do have a bit of a problem "worshiping their devices."

He laughed, "Although on the flip side, when they're doing that it gives me a little time to not be dragging them all over the city. But I also feel like the
screens detract them from having other opportunities to expand their minds in other areas."

Sheen went through his own period of addiction several years ago — Richards famously took the twins in at one point when Sheen and Mueller were both deemed
incapable of caring for them.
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
Who Are Mikaela Shiffrin’s Parents? All You Need to Know About Skiing Legend’s Family (Essentially Sports, 2023-11-03T20:45:11+00:00)
It’s kind of hard to feel that anywhere else”. She even shared that she was in the middle of a sports-illustrated photoshoot when her dad had the accident.

This left her feeling immense pain every time she would see her pictures from the shoot. Without her anchor, the grief would be so immense that she couldn’t
even get out of bed, said her mother. Eileen even stated, “She was so devastated. She couldn’t stop crying”.

ADVERTISEMENT Article continues below this ad

However, Taylor, unable to see his sister reeling from the pain one day, suddenly walked over to his mom and Mikaela and told her “You can’t quit on us”. He
spoke in an interview, calling the moment his moment of “selfishness,” and said, It’s what his dad would also want and how he would’ve handled the situation.
</item 34>

<item 35>
Fans react to most ‘heartbreaking’ scene in The Crown (The Independent - Life and Style, 2023-11-17T09:35:32+00:00)
“The last call between Harry, William and Diana is heartbreaking,” a third user commented.

In both the series and in real-life, Diana and Dodi - along with their chauffeur, Henri Paul - were killed on 31 August 1997 when their Mercedes-Benz was
pursued by paparazzi and crashed in the Pont de l’Alma tunnel in Paris. The mother of two was 36 years old.

The fatal car crash was recreated in the very first scene of season six. While the incident is not shown on-screen, a car carrying Diana and Dodi is seen
speeding past a man walking his dog, before entering the tunnel. As the vehicle’s horn blares, he calls emergency services on his cell phone.

Australian actor Elizabeth Debicki, who took over the role of Diana from Emma Corrin in season five, admitted it was “difficult to recreate” the scene -
especially with her character being hounded by the paparazzi. “It was heavy and very manic, and incredibly invasive.
</item 35>

<item 36>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Kalmus, trailed by a reporter, buzzed around the homestead like a giddy kid, hiking back and forth to a home in an eco-village near the Possibility Alliance
where he was living and working on his research. He tramped down a forest trail in bare feet, paused work for a midday dip in a shady stream and never changed
his T-shirt.

He ground his coffee with a mortar and pestle, thumbed through a book of Enneagram personality types on the porch with his son Zane and listened to Ethan’s
stories about sailing across the Atlantic in a cargo ship to avoid the carbon emissions of flying.

“I feel met by Peter,” Sarah Wilcox-Hughes said of Kalmus. “I don’t feel like there are many people prioritizing the needs of the planet as he is and we are.”

Kalmus found life in Belfast, and at the Possibility Alliance, slower, richer and more connected to the natural world.
</item 36>

<item 37>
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
</item 37>

<item 38>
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
</item 38>

<item 39>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
But now, as he's preparing for a return to television and focusing so much on parenting, things seem to be looking up.

Fox News Digital takes a look at other celebrity fathers who have raised or are raising their children on their own.

John Travolta

John Travolta and Kelly Preston were married in 1991, and they had three children together: Jett, who died at 16 in 2009; Ella, 22; and Benjamin, 13. Preston
passed away in 2020 after battling breast cancer.

In 2021, Travolta appeared on Kevin Hart's interview show "Hart to Heart" and shared an intimate conversation he had with Benjamin about the loss of his mother,
recalling, "(Ben) said to me once, 'Because mom passed away, I'm afraid you're going to.' I said, 'Well, it's a very different thing.' And I went through the
differences about my longevity and her limited life."
</item 39>

<item 40>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Last year, Cain told Fox News Digital that the decision to raise his son on his own "affected my career like I can't even explain. I turned down being one of,
if not the highest-paid actor on television, for a show that ended up going six years."

CLICK HERE TO GET THE FOX NEWS APP

"The contract was very attractive," he said. "But I was in the middle of a custody dispute, so I could either be a father or take that job. It took me a split
second, not even a split second."

Having a father in a child's home is something Cain called "hugely important," and he added, "I would never change what I've done in terms of being a father
versus a career."
</item 40>

<item 41>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 41>

<item 42>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Neighbors drop by without notice.

“We’ve created what existed 100 years ago,” Ethan Hughes said.

On a steamy August morning, Kalmus found himself huddled around a faded picnic table at the center of the homestead in Belfast, Maine, sipping his coffee with a
rare breed — people as alarmed by climate change as him.

climate scientist environmental (Evan Bush / NBC News)

Ethan, the charismatic, folksy co-founder of the Possibility Alliance, started the day off with a poem about a deer in the forest and then began to outline
daily chores — chopping wood, building a new deck, caring for goats.

Soon, talk turned to climate change and Kalmus’ grief began to flow as he shared findings from unpublished research on his projections of heat in moderate
emissions scenarios through the year 2300.

“Even in the coolest time of day, people will be dying if they don’t have air conditioning,” Kalmus told the group.

“Everything is already spinning out of control,” said Sarah Wilcox-Hughes, dismayed.
</item 42>

<item 43>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
BELFAST, Maine — How does it feel to be a climate scientist in 2023?

Let’s set the scene. Hundreds of picnickers are sprawled across a lawn speckled with colorful blankets. Yachts bob in the bay. Guitars blare, children wrestle
and dancers twirl across a concert lawn in the golden glow of a dying summer night.

It’s a picture-perfect August evening for the seaside town of Belfast’s “Summer Nights” concert series.

Off to the side, Peter Kalmus sits alone. His eyes are closed. His toes are tucked beneath his body. He’s catching an occasional side-eye from onlookers.

“When I’m meditating, I don’t feel anxious,” Kalmus later says, explaining that he strives for two hours of meditation a day to keep his climate anxiety at bay.
Otherwise, “it’s completely overwhelming.”

Many of us avoid thinking too deeply about the worst scenarios of climate change. He is fixated on them.
</item 43>

<item 44>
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
</item 44>

<item 45>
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
</item 45>

<item 46>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
If Tasha was here, someone could share this.' But yeah, we’re doing all right, you know?"

He said, "The thing Tasha and I really wanted to instill in them was manners. That may sound like such a basic thing, but I’ve heard so many adults say, 'Oh, my
God, your sons — they look you straight in the eye. They’re very polite and mannered.' It makes me proud. And it can get you through a lot, in a way. Just
showing respect for your fellow man."

LIAM NEESON'S ‘RETRIBUTION’ ACTION HERO ROLE LATEST IN STORIED CAREER MARKED BY LOVE AND LOSS

Neeson also admitted to "drinking too much" after losing his wife. In another 2014 interview, this one with "60 Minutes," he said that grief sometimes hit him
"like a wave. You just get this profound feeling of instability."
</item 46>

<item 47>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
"And so when he got the shower on, and he was whistling and singing in there and thinking Daddy's not around, all the sudden the ice-cold shower came on. And
all of a sudden, we heard downstairs the scream," Schwarzenegger said.

The former California governor also recently issued a warning that if young people are over-pampered, this nation may be "creating a generation of wimps and
weak people."

"You can only strengthen your character and become a really strong person inside if you have resistance, if you fail, if you get up again and if you work hard,"
Schwarzenegger said on "The Howard Stern Show."

ARNOLD SCHWARZENEGGER'S BODYBUILDER SON IS SPITTING IMAGE OF FAMOUS DAD

Reese Witherspoon

Reese Witherspoon is a mom of three.
</item 47>

<item 48>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
With my career as a photographer, I was in and out of the country a lot, spending money on rent when I wasn’t often at home – crazy when you’re in an industry
where there’s very little job security. Eventually, my parents said that maybe it was a good idea to move back home for a while so I could come and go with
minimal financial impact while I was establishing myself. I wasn’t so sure initially; I loved my freedom and struggled with the idea of falling back into
traditional parent/child roles in my late 20s. But when I started thinking about the benefits – particularly my parents’ home security systems, which are very
handy when you’ve got expensive gear – I accepted and moved back in.
</item 48>

<item 49>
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
</item 49>

<item 50>
Israeli girl spends 9th birthday in 'tunnels of Gaza,' with 'no friends, 'no light,' says distraught father (FOX News - Lifestyle, 2023-11-17T09:00:48+00:00)
A woman walked by and began tearing down the posters — a shocking indignity following the pain they had just shared and a visceral example of the intolerance
suffered by Israelis in the Middle East and in the United States.

The father, already deeply pained, was incensed. He shouted out angrily, while the woman moved quickly down the sidewalk. She raised a hand behind her as if to
mock the suffering father's pain.

"My daughter, she doesn't know if I was killed or kidnapped or somewhere else. She's in terror every day."

Further pain is still to come, Hand said, if and when the hostages return and find out loved ones have been killed and entire families massacred.

He's also haunted by the fear Emily has suffered since Oct. 7 and now here on what should be her joyous birthday celebration embraced by the love of their
kibbutz.
</item 50>
=== END ITEM id=fe2c3d503c56d4d4 ===

=== ITEM id=02ae008f41ed8e40 ===
Gold sentences and facts:
Sentence 0: But while this will probably come up later in the trial, Epic chose to focus more on simply painting Google as the bad guy on day one.
  Fact 0.0: This point will probably come up later in the trial.
  Fact 0.1: Epic chose to focus more on painting Google as the bad guy on day one.
  Fact 0.2: Epic chose to focus on this simply, on day one.
Sentence 1: She admits that she may have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue.
  Fact 1.0: The woman admits she may have misinterpreted the evidence.
  Fact 1.1: The woman maintains that Google manipulates Search to maximise ad revenue.
Sentence 2: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 2.0: The case was filed by the Arkansas-based publisher Helena World Chronicle.
  Fact 2.1: The case argues that Google "siphons off" news publishers' content.
  Fact 2.2: The case argues that Google siphons off news publishers' readers.
  Fact 2.3: The case argues that Google siphons off news publishers' ad revenue.
  Fact 2.4: The case argues this happens through anticompetitive means.

Retrieved items:
<item 1>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
The RSAs also motivate other companies to make or sell more Android devices, he said.

Expedia complains of too many ads on search, expensive ad payments

On November 1, Barry Diller, chair of Expedia and IAC, testified about his concerns regarding the increasing number of ads in search results having an impact on
organic listings.

“I must say I’m on the edge of revolt now that Google’s actions are so punitive, not just for Expedia but also for IAC and all the players that depend upon
something of a level playing field,” wrote Diller in a letter to Google back in 2019, according to Bloomberg.

Google CEO Sundar Pichai fired back that Google’s travel listings was one of the most popular experiences the company built.

Expedia execs also testified about the cost of ads and how increases had no impact on search results.
</item 1>

<item 2>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 2>

<item 3>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
Google will say that every Samsung Galaxy phone has “a competing app store right there on the homescreen,” even though Google apparently tried to quash that
store, too, fearing it could cost the company billions.

We caught Google trying to play the China card in a pre-briefing with press, reminding us that Epic is 40 percent owned by Chinese company Tencent — even though
Google itself allegedly considered teaming up with Tencent to eliminate the Epic threat. While the parties can’t argue it in court, Google can attempt to subtly
play the China card: “Google may ask a witness once about Tencent’s domicile,” reads one of Judge Donato’s orders.

In the same press briefing, Google suggested to journalists that Epic should have joined the company’s “User Choice Billing” program if it wanted an alternative
payment system, instead of suing. But that program didn’t exist until 2022, long after the lawsuit, and it only knocks 4 percentage points off Google’s fee.

When should we expect a jury verdict?
</item 3>

<item 4>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
When online magazine The Atlantic modeled what would happen if Google integrated AI into search, it found that 75% of the time the AI would answer the user’s
query without requiring a click-through to its website, losing it traffic. This could have a major impact on publishers’ traffic going forward, as Google today
drives nearly 40% of their traffic, according to data from Similarweb.

Some publishers are now trying to get ahead of the problem. For example, Axel Springer just this week inked a deal with OpenAI to license its news for AI model
training. But overall, publishers believe they’ll lose somewhere between 20-40% of their website traffic when Google’s AI products fully roll out, The WSJ’s
report noted.

The lawsuit reiterates this concern, claiming that Google’s recent advances in AI-based search were implemented with “the goal of discouraging end-users from
visiting the websites of Class members who are part of the digital news and publishing line of commerce.”
</item 4>

<item 5>
The Epic v. Google trial may come down to simple v. complicated (The Verge, 2023-11-07T15:00:40+00:00)
(Google told The Verge over email that this refers to how many users have enabled the Android sideloading flow, not necessarily followed through with an
install.) “A billion people have done it after getting notified of the potential risks,” Pomerantz said. “That’s because Android users have a real choice.”

Google also took its own turn trying to paint Epic as the bad guy. First, it pointed out how Epic hatched a secret plan called “Project Liberty” to quietly
update Fortnite with code to bypass app store fees, get its app kicked off Apple’s and Google’s app stores, and sue.

Then, it showed off a few out-of-context quotes from internal Epic communications — suggesting that phrases like “How do we not look like the bad guys?” and
“Just planting the nefarious seed now” and “I mean everything we’re attempting is technically a violation of Google’s policy, right?” showed that Epic knew it
was breaking bad at the time it did the deed.
</item 5>

<item 6>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The example given was replacing a search for “children’s clothing” with “NIKOLAI-brand kidswear”. Loading Google rejected this in very strong terms, saying the
piece was misleading and inaccurate while denying ever altering search terms. Wired removed the article for not meeting its standards, but the degree to which
it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part. A suspicion of
privacy invasion and inappropriate data handling follows the company at all times.

Grey herself is a former vice-president at DuckDuckGo, a privacy-focused company founded explicitly to counter giants such as Google. She admits that she may
have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue. So what does Google say? In a post on X, Google’s
official search liaison, Danny Sullivan, said ad systems do not affect the organic results, i.e. the list of blue links in search results that are not
sponsored.
</item 6>

<item 7>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
On October 19, Expedia’s former chief operating officer, Jeff Hurst, told the court the company’s ad fees increased tenfold from $21 million in 2015 to $290
million in 2019. And yet, Expedia’s traffic from Google did not increase. The implication was that this was due to direct competition from Google itself. Hurst
pointed out that Google began sharing its own flight and hotel data in search results in that period, according to The Seattle Times.

European antitrust fine spurs Google to beef up search engine quality

The government argued on November 10 that Google only endeavored to enhance its search engine in the European Union after it was hit by a €5 billion antitrust
fine in 2018, internal documents revealed, according to Bloomberg.

The EU’s antitrust order forced Google to offer Android phone users a screen with five search engine options to choose from, according to the DOJ.
</item 7>

<item 8>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A new class action lawsuit filed this week in the U.S. District Court in D.C. accuses Google and parent company Alphabet of anticompetitive behavior in
violation of U.S. antitrust law, the Sherman Act, and others, on behalf of news publishers. The case, filed by Arkansas-based publisher Helena World Chronicle,
argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means. It also specifically cites new AI
technologies like Google’s Search Generative Experience (SGE) and Bard AI chatbot as worsening the problem.

In the complaint, Helena World Chronicle, which owns and publishes two weekly newspapers in Arkansas, argues that Google is “starving the free press” by sharing
publishers’ content on Google, losing them “billions of dollars.”

In addition to new AI technologies, the suit points to Google’s older question-and-answer technologies, like the “Knowledge Graph” launched in May 2012, as part
of the problem.
</item 8>

<item 9>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
“When a user searches for information on a topic, Google displays a ‘Knowledge Panel’ to the right of the search results. This panel contains a summary of
content drawn from the Knowledge Graph database,” the complaint states. “Google compiled this massive database by extracting information from Publishers’
websites — what Google calls ‘materials shared across the web’ —and from ‘open source and licensed databases,'” it says.

By 2020, the Knowledge Graph had grown to 500 billion facts about 5 billion entities. But much of the “collective intelligence” that Google tapped into was
content “misappropriated from Publishers,” the complaint alleges.

Other Google technologies, like “Featured Snippets” where Google algorithmically extracts answers from webpages, were also cited as shifting traffic away from
publishers’ websites.

More importantly, perhaps, is the suit’s tackling of how AI will impact publishers’ businesses. The problem was recently detailed in a report on Thursday by The
Wall Street Journal, which led with a shocking statistic.
</item 9>

<item 10>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 10>
=== END ITEM id=02ae008f41ed8e40 ===
