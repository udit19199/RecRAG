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

This file has 1 items.

=== ITEM id=cffd5d27cac57c96 ===
Gold sentences and facts:
Sentence 0: Stars like Arnold Schwarzenegger, who admitted to being like a "drill instructor" when his kids were young, and Reese Witherspoon, who recently said she wants kids to deal with failure more directly, have shared their harsher parenting styles in interviews.
  Fact 0.0: Arnold Schwarzenegger admitted to being like a "drill instructor" when his kids were young
  Fact 0.1: Arnold Schwarzenegger has shared his harsher parenting style in interviews
  Fact 0.2: Reese Witherspoon recently said she wants kids to deal with failure more directly
  Fact 0.3: Reese Witherspoon has shared her harsher parenting style in interviews
Sentence 1: The Scooby-Doo star isn’t the only celebrity to publicly call out Roblox’s parental controls.
  Fact 1.0: The Scooby-Doo star is not the only celebrity to publicly call out Roblox's parental controls

Retrieved items:
<item 1>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
She shares her eldest children, Ava and Deacon, with ex-husband Ryan Phillippe, and her youngest, Tennessee, with ex-husband Jim Toth.

In a recent interview on the "Good Inside with Dr. Becky" podcast, the Oscar-winner said she wants to see kids live with failure a little more.

"I see this a lot with parents – I don't know when we stopped letting our kids fail. Like I learned so much from the paper I didn't turn in or the demerits I
got, so I got detention. I was suspended from school," she recalled.

She added, "And my parents didn't say, ‘Uh, she didn't deserve that,' and take me out of school. They actually let me sit in it and feel uncomfortable. So, I
think learning from failure is actually a valuable tool that you can't take away from kids, right? You rob them if you don't let them sit in the discomfort of
the experience."
</item 1>

<item 2>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
But as for social media as a whole, of which Reddit would presumably play a part, Ohanian said it brings out the “worst parts of our nature in many ways.”
What’s more, he expressed worries about the desire for people to be first and win on whatever leaderboard a platform features, which then leads to a situation
where misinformation is able to spread.

Humans evolved trusting the faces & voices we knew around the campfire. The idea of believing something bc of experts/institutions you've never met is actually
new to our species. I visited @UVADemocracy + chatted with @karaswisher + @dkroy about what's next for social media. pic.twitter.com/PMBXi7T3vv — Alexis Ohanian
🇦🇲 (@alexisohanian) October 31, 2023

“Now, there’s so much pressure to be first, and UGC — user-generated content — will always win. It won’t always be right, though.
</item 2>

<item 3>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
CHRISTMAS TREE SHOPPING? HERE'S HOW TO SELECT THE PERFECT ONE FOR YOU

"Aside from the time I asked my husband to turn our bathroom into a Hallmark movie and he actually pulled it off, unrealistic expectations around Christmas
usually just set up moms for inevitable disappointment," Keeley said.

"Beautiful family Christmas memories can be made without the drive-in ‘Grinch’ movie, the tacky light tour and the neighborhood Christmas cookie bake-off all in
the same weekend."

Instead, parents should "take it easy and leave plenty of room to relax," said Keeley.

2. Using Christmas as a bribe

While it’s easy for parents to use a message of "be good or else" as a parenting tactic before Santa Claus comes down the chimney, Keeley said this approach
lowers parenting standards.

"I refer to this tactic as ‘stooping to Santa,’" she said. "Don’t lower your parenting standards to bribery, especially around a season and a character that is
supposed to symbolize peace and goodwill on Earth."
</item 3>

<item 4>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
In the last few years I’ve witnessed friends and family dashing to help parents with poorly designed online banking systems, unruly fridge alarms, “upgraded”
software that has changed beyond recognition, apps and phones that don’t function as expected, and numerous other technical challenges.

Frankly, technology is often baffling to me, too. Luckily I have kids who delight in parenting me – advising, explaining and guiding me on all things digital.
But studies suggest that this helpfulness might not be as beneficial as we think. Grappling with new and baffling things forces the ageing brain to work in
novel ways. A recent study from the University of Texas involving more than 200 elderly adults found that those who engaged with technology had better cognition
and memory than their non-engaging peers.

Digital engagement – whatever the device – protects the brain

Even the stress we experience while battling with our computer can be helpful, sharpening our mental acuity. The study authors concluded that digital engagement
– whatever the device – protects the brain.
</item 4>

<item 5>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I do believe someday someone will build a dating app on Roblox. It’ll be very safe. It’ll be for 17-and-up people, and it’ll be an interesting way for people to
connect.

Talk to me about this advertising push you guys are also making and how it connects to the changing demographics of the user base. Are they related? And how big
do you see the ads business becoming?

I think it’s really interesting. The amount of engagement is north of 5 billion hours per month on the platform, and more and more of that is north of
17-year-old engagement. And when we think about what advertising is, a lot of it is fandom. It’s seeing a poster of something I like, maybe historically seeing
something in a newspaper. More recently seeing something as a web banner, and then more recently seeing something as a very native natural video segment or
something like that. But we do believe there’s something beyond that, which is the 3D experience.
</item 5>

<item 6>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
To help keep their kids grounded, Kunis revealed in a 2020 interview on "The Late Show with Stephen Colbert" how she keeps their privilege in check.

"I like to remind them that Mommy and Daddy have money, but they’re broke all the time," she said with a laugh. "That is not their bedroom, it is my bedroom
that I’m letting them use, so they better take good care of it."

She continued, "I say this in jest, but really they don’t have things … they’re raised on hand-me-downs from girlfriends’ kids’ clothing; we garden."

Kunis noted her kids are lucky to be born into a famous family and wants to ensure they are grateful.

"Our kids are super-fortunate," she said. "Regardless, they were born at the right time to the right people, and I love them, but they’re not going to be
entitled a--holes."
</item 6>

<item 7>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Typical enough for an adaptation, some of the more complicated lore has been stripped out, though it could probably be reintroduced in any sequel. This does
make the movie more accessible for franchise newcomers, whether Blum wanted that or not.

Also, fans might expect more screen time than they actually get for the core animatronics team of Freddy, Bonnie, Chica, Foxy, and Carl the Cupcake.

Is Five Nights at Freddy’s safe for kids?

For an ostensible horror franchise — one based on nostalgia for and subversion of animatronic characters that date to the 1980s — the Five Nights at Freddy’s
games have a surprising amount of young fans. Its kid appeal is an echo of a time when playgrounds were alight with elementary school kids describing the antics
of Freddy and/or Jason, whether witnessed firsthand or pieced together from rumors.
</item 7>

<item 8>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
Gellar - who shares son Rocky, 11, and daughter Charlotte Grace, 14, with husband Freddie Prinze Jr - shared a screenshot from her iPhone, displaying a
notification that her iCloud account “has been disabled” in the App Store and iTunes.

“This is what I’ve been dealing with after my son’s @Roblox got hacked,” she wrote on her Instagram Story. “I had to cancel my credit card and now my life is
basically cancelled.”

The Cruel Intentions actor added: “@Roblox Why don’t you have better parental help?!?”

Roblox is a widely-popular online game platform that “lets you play, create, and be anything you can imagine,” according to its description on the Microsoft
Store. It allows players to customise characters and play minigames within the game. While Roblox is free to download on a number of platforms - including
Android and iOS smartphones, Xbox game consoles, and Windows computers - players can also spend money on in-game items and customisations.
</item 8>

<item 9>
Want to help your kids achieve their potential? This expert has some advice (The Age, 2023-12-01T18:00:00+00:00)
“Parents may well push their kids in directions that seem to be really practical, but don’t know what employers actually value,” says Grant. “There’s such a
premium on the character skills or what some people call soft skills or behavioural skills: communication, teamwork, leadership.” Soft skills, a term that
originated in the 1960s from US Army psychologists tasked with developing proficiency in soldiers beyond the literal “hard skills” of working with weapons and
machines, are becoming increasingly important in a world where technology may replace other jobs. Adam Grant has advice for parents who want to help their kids
reach their potential. Grant recounts chatting with a “very influential person in tech”, who told Grant it was impossible to plan a career more than a couple of
years ahead – when he graduated from university, the likes of Mark Zuckerberg and Elon Musk hadn’t yet finished school. “We couldn’t predict what kinds of
companies were going to exist, and we didn’t know what kinds of jobs were going to exist,” he says.
</item 9>

<item 10>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
A newly unredacted version of the multi-state lawsuit against Meta alleges a troubling pattern of deception and minimization in how the company handles kids
under 13 on its platforms. Internal documents appear to show that the company’s approach to this ostensibly forbidden demographic is far more laissez-faire than
it has publicly claimed.

The lawsuit, filed last month, alleges a wide spread of damaging practices at the company relating to the health and well-being of younger people using it. From
body image to bullying, privacy invasion to engagement maximization, all the purported evils of social media are laid at Meta’s door — perhaps rightly, but it
also gives the appearance of a lack of focus.

In one respect at least, however, the documentation obtained by the attorneys general of 42 states is quite specific, “and it is damning,” as AG Rob Bonta of
California put it. That is in paragraphs 642 through 835, which mostly document violations of the Children’s Online Privacy Protection Act, or COPPA.
</item 10>

<item 11>
Blue Halloween buckets for autism: What they mean and why they're sparking controversy (FOX News - Lifestyle, 2023-10-31T20:13:41+00:00)
Parenting expert and child psychologist Dr. Michele Borba commented on the controversy, telling Fox News Digital that it’s "always advisable not to label a
child — unless it’s for a positive reason."

CALIFORNIA MAN WITH SEVERE AUTISM BEATS RUBIK'S CUBE WORLD RECORD: ‘EXUBERANCE IN OUR HEARTS’

"Negative labels can impact a child’s self-confidence," said the California-based psychologist. "But no one knows a child better than a parent."

Borba suggested that parents should consider whether the label hurts or helps their child interact with others.

"For instance, is the child speech delayed? Does he have difficulty interacting with others or expressing his needs? Are others (including his peers) aware of
the child’s challenges?" she questioned.

"The ultimate goal is for the child to have a fun Halloween," Borba said. "The parents should never be concerned about others’ responses; only do what is best
for [the] child."
</item 11>

<item 12>
YouTube demonetizes popular content creator SSSniperwolf after doxxing accusations (Polygon, 2023-10-25T18:18:06+00:00)
The debate over “reaction” content on YouTube has been brewing for years, but a recent incident between two creators has refueled the urgency of the
conversation.

The debate centers on Alia “SSSniperwolf” Shelesh, a YouTuber with over 34 million subscribers, and Jack “Jacksfilms” Douglass, a YouTuber with 4.9 million
subscribers. The two have been feuding online over the past year, but it came to a head this weekend, as Douglass said that Shelesh showed up to his home and
filmed the outside of his residence on Saturday. Shelesh shared a video of the incident as an Instagram story, saying “let’s talk like adults,” according to a
report from NBC News. On Oct. 20, YouTube said that Shelesh’s account would be temporarily demonetized.

What led to this confrontation, and why did it ignite such a firestorm of controversy online?

What is ‘reaction content’ and why is it so controversial?
</item 12>

<item 13>
YouTube influencer who gave parenting advice pleads guilty to horrific child abuse (Fortune, 2023-12-18T22:35:52+00:00)
Eventually, Franke’s four youngest children were taken into state custody.

Franke and Hildebrandt were each charged with six felony counts of aggravated child abuse. They have remained jailed since their arrests.

During Franke’s incarceration, “she has actively engaged in an introspection that has allowed her to reset her moral compass and understand the full weight of
her actions. Ms. Franke is committed to taking responsibility for the part she played in the events leading up to her incarceration,” the statement said.

The boy told investigators that “Jodi” put the ropes on his ankles and wrists and that they used cayenne pepper and honey to dress the wounds caused by the
ropes, according to a search warrant.

Hildebrandt has agreed not to see patients until the allegations are addressed by state licensing officials. Her next court hearing is set for Dec. 27,
according to court records. Her attorney, Douglas Terry, did not immediately return a phone call seeking comment on the allegations made against Hildebrandt in
the statement by Franke’s attorney.
</item 13>

<item 14>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
For users, we don’t want them to be gated from having these custom experiences at their fingertips,” Cherry Park, director of product marketing at Discord, told
Engadget. “In terms of the way we architecture and build it, there are a couple of solutions. Some are easier, some are more difficult, and you're going to see
us experiment with a few of them over the next few quarters.”

Discord promised to share more about its efforts around app portability in the near future. In the meantime, Nitro subscribers will get a chance to test new
features before they become available to the public.

Update, October 20, 2023, 11:20 AM ET: This story has been updated to note that these feature are rolling out in the coming weeks, not this week as the post
originally said. We also removed a mention that Discord would automatically delete potentially sensitive content from strangers. This was originally part of a
briefing we received on the new features, but it was not included in the final release.
</item 14>

<item 15>
Martin Scorsese gets quizzed by his daughter on internet slang (The Independent - Life and Style, 2023-10-10T14:00:16+00:00)
This isn’t the first time Scorsese has made a special appearance in one of his daughter’s TikTok videos. In April 2021, Francesca went viral when she asked her
father to identify “feminine products”, such as an eyelash curler, bobby pins, a hair donut and nipple pasties.
</item 15>

<item 16>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
While Donna said she couldn’t pick which of her sons to root against, Jason then joked: “Remember if you choose me, Wyatt and Elliotte grow up without a
father.”

Travis then chimed in to joke about wanting to start his own family. “I gotta start breeding,” he said. “I’ve gotta start breeding, to all the breeders out
there.”

Jason then responded to his brother’s remark with: “Please don’t,” before Donna advised: “Wait until you find the right person. Find the right person.”

However, Travis still doubled down on his plan, as he quipped: “I’m gonna find a breeder, and I’m gonna get kids so that mom can love me again.”

On X, formerly known as Twitter, fans have called Travis out for his seemingly sexist remarks and claimed that he shouldn’t have been referring to women as
“breeders”.
</item 16>

<item 17>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
MILA KUNIS AND ASHTON KUTCHER LAUGH OFF CRITICISM RECEIVED FOR THEIR BATHING ROUTINE CONFESSION

Candace Cameron Bure

"Full House" star Candace Cameron Bure is a proud mom of three with husband Valeri Bure: Natasha, Lev and Maksim, who are now all in their early 20s.

When her kids were teenagers, Bure spoke with L.A. Parent about her parenting style, noting that she can be "strict."

"I hope my kids would say that I’m a loving mom," Bure said. "They would also describe me as strict. We set firm boundaries, but there is always love and
grace."

She continued, "I’m the mom that needs to meet the parents before my kids can go to a new friend’s house. I want to know who they’re with, where they’re going.
</item 17>

<item 18>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Clay Christensen has this concept of jobs to be done. Who are they firing? What jobs are they firing in order to be on Roblox?

I asked this from the point of view of a parent of three kids, the middle of whom — for all intents and purposes, it’s crack when it comes to Roblox. It’s
highly, highly regulated by her parents.

AH: Yeah, how dystopian is this going to be?

DB: Yeah. We’re actually very optimistic. And I think we’re optimistic because, in the specter of social media, there’s a wide range of things that people do on
social media. Some consume a lot of short video content and trigger dopamine. Some are “compare my life with your life and accelerate FOMO.” Some are hopefully
similar to the feeling of, “Well, my kid’s on the phone with their friends. They’re connecting, inventing, hanging out.”
</item 18>

<item 19>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
White House deputy chief of staff Jen O’Malley Dillon told Axios that the administration is trying to not only reach young people, but “people whose main way of
getting information is digital.”

“If you’re not going to be directly on the platform, having surrogates — whether those be influencers, celebrities, normal people — do the messaging, that’s
likely going to be reaching people at a more personal level anyway,” Henry said.

“Everyone has a vested interest, for the most part, in what the president of the United States has to say, but if it’s your friend, if it’s this person you’ve
followed for five years, you have a vested interest that’s a little bit more personal. Usually that’s more effective.”

The “influencer army” strategy could be legally and ethically murky when influencers are paid to spread political messaging, potentially skirting both federal
campaign ad laws and platform rules. TikTok bans political ads, and in recent elections, cracked down on posting sponsored political content.
</item 19>

<item 20>
Blue Halloween buckets for autism: What they mean and why they're sparking controversy (FOX News - Lifestyle, 2023-10-31T20:13:41+00:00)
"The blue bucket can be a teaching tool for others; however, it should never be about others — it should always be about your child."

"In an ideal world, all adults would understand that not everyone communicates the same way, and that one's ability to communicate does not indicate one's
interest in candy," she said. "But, the reality is that not all adults know this."

CLICK HERE TO GET THE FOX NEWS APP

"It's exhausting teaching others to be inclusive," Coleman added. "So, yes, the blue bucket can be a teaching tool for others; however, it should never be about
others — it should always be about your child."

Madeline Farber contributed to this report.
</item 20>

<item 21>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
This has to be in all ages. So we started with the notion that this is going to be a platform for six-year-olds and 60-year-olds. The most recent earnings
report, we shared that 17 through 24 is the fastest-growing segment on the platform, growing I think north of 33 percent year on year. So we’ve actually stopped
using the term “aging up” right now. We have a very substantial over-17 user base. The thing you were experiencing is we have started allowing our creators,
when you’re validated with your photo ID and we know for sure you’re 17, to start easing into some of those more mature experiences that you might consider kind
of grown-up experience.

I’ve seen some trailers, like there was one you guys showed at RDC a couple of weeks ago that looked like Grand Theft Auto in Roblox. I mean, the graphics were
very impressive.
</item 21>

<item 22>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
And it’s not just generative AI, but it’s generative AI that might look and act like you in a virtual space. So that’s the more sci-fi future.

So that’s an AI trained on my Roblox persona and data to be like me?

That’s right. If you so choose and you so want that, then that could be an opportunity.

Audience Q&A

Alex Heath: Dave is very good at these Q&As. He does them a lot at his conferences.

David Baszucki: I don’t. Oh, I do them with developers.

AH: Yeah, I’m just saying give him good questions. Give him hard questions.

DB: Thank you, I think.

Cathy Hackl: Hi Alex and David. Cathy Hackl. I’m a tech and gaming executive at Journey, a Roblox player, and the mother of an 11-year-old Roblox developer that
makes about a hundred dollars a month from his builds.

DB: Oh, my gosh.
</item 22>

<item 23>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In the event MEPs got some bare bones detail.

Asked for a list of these contacts, the commissioner responded that she’d met with Google six times; Microsoft, Meta and TikTok three times each; twice with
Twitter (X); and once apiece with Apple and Amazon. She also said she’d met with the child safety organizations Thorn (twice) and Brave Movement (twice); and
with Tech Alliance and ICANN once apiece.

In wider responses related to concerns about how much commercial interest had influenced the Commission, Johansson highlighted her decision for the
CSAM-scanning proposal to be “technology neutral” — meaning the draft regulation does not support any specific tech solution — with the suggestion being EU
lawmakers had resisted lobbying by companies for a law that would explicitly favor their existing tech tools.

She also denied that only Thorn and Microsoft have technology “that is necessary for the scanning” — claiming that’s “absolutely not true”.

“There are no specific technologies mentioned [in the proposal] and I think this is an important part.
</item 23>

<item 24>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
While the playing habits of a Twitch streamer don’t represent the average player by any means, content creators certainly shape public opinion about games.

“Negative sentiment is very profitable,” says the AAA game developer, who noted that social media platforms are built to highlight popular — and sometimes
caustic — content. This dynamic sets up an inherent tension between game developers and hardcore players like Twitch streamers, who are not the main audience of
most games but are often some of the most visible players.

“I don’t at all think that streamers are embodying some typical player behaviors, like ‘Brandon,’” the developer continues, posing a name for an imaginary
everyday consumer. “There’s definitely a model of consumers nowadays who probably parrot those sentiments. They did not arrive at those conclusions themselves.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium”

The misinformation will vary, but Twitch both shapes that discourse while also becoming the very metric that people use to make sense of a game’s situation.
</item 24>

<item 25>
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
</item 25>

<item 26>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
The study authors concluded that digital engagement – whatever the device – protects the brain. These findings reflect earlier studies that discovered that
older people who made active use of technology were less likely to get dementia.

Dr Eamon Laird, researcher in health and ageing at Limerick university, agrees that we should be encouraging older parents to try new things. And the further
out of their comfort zone they feel, the better. “It’s always good to keep the mind active and fresh,” he told me. “New challenges can help build and maintain
new brain connections and can be good for brain and overall health.”

If older people use technology to keep in touch with extended family and friends, that’s a double whammy. When my 84-year-old mother recently joined Instagram,
she not only expanded her grey matter but she also found an effective means of staying in touch with her grandchildren.
</item 26>

<item 27>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
In a statement to The Independent, a Roblox spokesperson revealed the company is looking into Gellar’s complaint. “We are looking into this case and we reached
out directly to the user to help. We are committed to ensuring that our users have a positive experience on the platform,” they said. “In partnership with
safety groups, we’ve developed tools and resources like our Parent & Caregiver Guide and other helpful resources for parents to have conversations with their
kids and teens about staying safe, spending controls and protecting their account. Our support team works with parents and users directly 24/7 and can be
contacted with questions here,” they added, including a link to its support page.

The Scooby-Doo star isn’t the only celebrity to publicly call out Roblox’s parental controls.
</item 27>

<item 28>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
Meta’s position that apps are somehow different, then, is a fairly extreme position to take.

“Instead of designing its products with kids’ safety and privacy in mind, Meta would rather push blame onto parents and other companies to obscure the damage
they’ve already done to young people,” said Sacha Haworth, executive director of the Tech Oversight Project, a nonprofit devoted to reigning in Big Tech, in
reaction to the news. “No one disputes that Google and Apple need to do more to protect children on their platforms, apps and devices. That fact does not
absolve Mark Zuckerberg or Meta for years of willful negligence, and this announcement shows that the company’s outright hostility toward protecting kids is
sewn into the fabric of its profit model.”

Apple and Google did not return requests for comment.

Updated, 11/15/23, 4:40 PM ET, with comment from Tech Oversight Project.
</item 28>

<item 29>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“It saddens me to hear that my ex husband has decided to discuss the relationship between me and my children … As we all know, raising teenage boys is never
easy for anyone,” she wrote. “It concerns me the fact that the reason is based on my Instagram … It was LONG before Instagram … I gave them everything … Only
one word: HURTFUL.”

Asghari went on to accuse Federline of using their sons to “vilify” his wife, and claimed her ex-husband’s “gravy train will end soon, which probably explains
the timing of these hurtful statements.”

“There is no validity to his statement regarding the kids distancing themselves and it is irresponsible to make that statement publicly,” Asghari wrote on
Instagram.

Following Federline’s comments, Spears’s attorney Mathew Rosengart said in a statement obtained by Variety that Federline has created “legal issues” for
himself, after posting private videos of Spears sternly speaking with her children without her consent.
</item 29>

<item 30>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
Though he’s glad that access to the technology has broadened, that has come with many complications.

“I don’t like the idea that the internet I’m so nostalgic for was actually an ivory tower,” he said, but on the flip side, he said, we’re all exposed to more
people, in real-time, than we could have ever fathomed. And that can put people at odds with one another and with everyone’s different versions of the truth —
even if their truth is believing in something as far-fetched as the earth being flat, he said, pointing to one example that has a following on Reddit.

Meanwhile, asking platforms like Facebook, Twitter, or Reddit to be in charge of verifying truth and accuracy is a difficult task, he said. Ohanian also called
out TikTok as “an arm for the Chinese government” that’s really good at “feeding us what we want, when we want it” — in other words, not always a fountain of
truth, either.
</item 30>

<item 31>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
They choose to do things that maximize the frequency of use of that platform by children, and the duration of that use. They could end all this today if they
wanted, they could easily keep those under 13 from accessing their platform. But they’re not.”

You can read the mostly unredacted complaint here.

(This story has been updated with a comment from Meta.)
</item 31>

<item 32>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Meanwhile Sophie, who was named Ubisoft's content creator of the year, told the BBC she "just wants the games to win".

"We want everyone to be able to play video games that they want to play, we want them to be accessible for everyone," she said.

"Obviously, we're going to have our opinions, but if the end result is good games, that's fine with us."

This Instagram post cannot be displayed in your browser. Please enable Javascript or try a different browser. View original content on Instagram The BBC is not
responsible for the content of external sites. Skip instagram post by cadaea Allow Instagram content? This article contains content provided by Instagram. We
ask for your permission before anything is loaded, as they may be using cookies and other technologies. You may want to read Meta’s Instagram cookie policy,
external and privacy policy, external before accepting. To view this content choose ‘accept and continue’. Accept and continue The BBC is not responsible for
the content of external sites.
</item 32>

<item 33>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
The couple has been honest about the trials and tribulations of raising their kids, especially to keep them grounded.

"It’s very important to me that they share a bedroom. I think their lives will be easier than most other people’s on the planet, and to develop a good
character, it’s important to always be going through something," Bell told Self in 2020.

"I like the fact that they will have to figure out how to share a bedroom, figure out how to share your closet, figure out how to share your space," she
continued. "If that’s the worst thing about your life, that you have to share a bedroom with your sister, you’re going to be OK."

CLICK HERE TO GET THE FOX NEWS APP

Bell also laid out her strict screen-time rules, but she admits they get a little lax on the weekends.

"They’re not allowed to play with our phones or have any screens really.
</item 33>

<item 34>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
In the season one premiere of The Kardashians, Hulu star Kim Kardashian went head to head with Roblox after her son Saint discovered what claimed to be unseen
footage of her 2007 sex tape with her ex-boyfriend Ray J.

Saint, eight, was playing Roblox on a family member’s iPad when an icon of Kardashian’s infamous crying face popped up on his screen. When he showed his mother
the icon, she pulled the iPad away after reading that the Roblox minigame had been registered under the username “KimsNewSexTape”.

The billionaire business mogul later shared in the episode that she planned on “suing” Roblox for using her name and likeness for a game. “I have all the time,
all the money, and all of the resources to burn them all to the f***ing ground,” Kardashian said, adding: “This is supposed to be unreleased footage from my old
tape, this is the last thing I want as a mom, for my past to be brought up 20 years later.”
</item 34>

<item 35>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Will Smith y Jada Pinkett Smith (Getty Images)

According to Lucas, some of the controversy surrounding Will and Jada’s relationship ties back to the 2022 Academy Awards - when the King Richard star jumped
onto the stage and struck Rock across the face after the comedian made a joke about Jada’s shaved head, which is a result of her alopecia. “Keep my wife’s name
out of your f***ing mouth,” Will yelled. Now that it’s been revealed the couple was separated at the time, Lucas questioned Will’s behaviour and word choice
during the awards ceremony.

“That’s a weird reaction to have somebody who you’ve been broken up with for six years, you know? So, were they really broken up or is Jada saying that as an
attention-seeking thing?” he asked.

However, Winter still believes the controversial incident speaks different volumes about the work Will has put into his relationship.
</item 35>

<item 36>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
It’s difficult to extrapolate from the 2015 and 2020 numbers to today’s (which, as we have seen from the evidence presented here, will almost certainly not be
the whole story), but Bonta noted that the large figures are presented for impact, not as legal justification.

“The basic premise remains that their social media platforms are used by millions of children under 13. Whether it’s 30 percent, or 20 or 10 percent… any child,
it’s illegal,” he said. “If they were doing it at any time, it violated the law at that time. And we are not confident that they have changed their ways.”

An internal presentation called “2017 Teens Strategic Focus” appears to specifically target kids under 13, noting that children use tablets as early as 3 or 4,
and “Social identity is an Unmet need Ages 5-11.”
</item 36>

<item 37>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Parenting no longer starts and stops with our children. Nor is it confined to those who have children. In a time of unrelenting change and ever-extending life,
most of us will – at some stage – find ourselves “parenting” our own parents.

Indeed, many of us – particularly those who had families later – will find ourselves simultaneously parenting our kids and our parents. In one breath we’ll be
begging our children to swap French fries for vegetables, and in the next breath we’ll be urging our parents to exchange cake for sardines. Little wonder
today’s midlifers are known as the sandwich generation.

The relentless pace of technology – accelerated by the Covid-19 pandemic – has made everything infinitely more complicated, leaving many older (and not-so-old)
people baffled and frustrated.
</item 37>

<item 38>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
"They’re not allowed to play with our phones or have any screens really. They are allowed to watch TV on the weekends, and we’re pretty liberal with it, which
I’ve been considering paying more attention to," she said. "But since they’re not allowed at all during the week, they will wake up at 6:30 on a Saturday
morning, and they will watch TV until noon. I will also sleep until 9:45, which is really nice, and then get stuff done."

The "Frozen" star added, "But I will say, I notice how hard it is to pull them away from the TV at noon."
</item 38>

<item 39>
YouTube influencer who gave parenting advice pleads guilty to horrific child abuse (Fortune, 2023-12-18T22:35:52+00:00)
The Franke family was criticized online for its “8 Passengers” video blog showing parenting decisions including banning their oldest son from his bedroom for
seven months for pranking his younger brother. In other videos, Ruby Franke talked about refusing to take lunch to a kindergartener who forgot it at home and
threatening to cut the head off a young girl’s stuffed toy to punish her for cutting things in the house.

In one video, Franke said she and her husband told their two youngest children that they would not be getting presents from Santa Claus one year because they
had been selfish and weren’t responding to punishment like being kept home from school and cleaning the floorboards.

The YouTube channel, which started in 2015, ended after seven years.

Franke’s husband, Kevin Franke, has filed for divorce.
</item 39>

<item 40>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
According to Polygon, the developer of the minigame was reportedly banned from the online platform when the episode aired in April 2022. In a statement to the
outlet, a spokesperson from Roblox confirmed the existence of the game, but explained that the “referenced video was never available on our platform”.

“The referenced video was never available on our platform - we have strict moderation and policies to protect our community, including zero tolerance for sexual
content of any kind which violates our Community Rules,” the spokesperson said. “The text reference to the tape that got around our filters was quickly taken
down and fortunately visible only to an extremely small number of people on the platform. We also swiftly took down the associated experience and banned the
community developer involved with the incident.”
</item 40>

<item 41>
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
</item 41>

<item 42>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
In June, NBC News identified 35 cases over a period of six years where adults had allegedly used the platform to kidnap, groom or sexually assault minors. The
outlet also found 165 cases where authorities were prosecuting adults for sharing CSAM over Discord or allegedly using the platform to extort young users into
sending sexual images of themselves.

In the aftermath of the report, Discord banned teen dating servers and changed its safety policies to ban the sharing of AI-generated CSAM. It also announced
new rules explicitly prohibiting any other kind of text or media content that sexualizes children. At the same time, the company introduced Family Center, a
dashboard for parents and guardians to keep track of what their teens are doing on Discord.

Discord

“Teens are still in the process of learning about themselves and what it means to be online, and our new safety features are rooted in providing them with
agency on the platform, to give them ways to learn and grow in safe and age-appropriate online spaces,” said Savannah Badalich, senior director of policy at
Discord.
</item 42>

<item 43>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
This law created very specific restrictions around young folks online, limiting data collection and requiring things like parental consent for various actions,
but a lot of tech companies seem to consider it more suggestion than requirement.

You know it is bad news for the company when they request pages and pages of redactions:

This recently happened with Amazon as well, and it turned out they were trying to hide the existence of a price-hiking algorithm that skimmed billions from
consumers. But it’s much worse when you’re redacting COPPA complaints.

“We’re very bullish and confident in our COPPA allegations. Meta is knowingly taking steps that harm children, and lying about it,” AG Bonta told TechCrunch in
an interview. “In the unredacted complaint we see that Meta knows that its social media platforms are used by millions of kids under 13, and they unlawfully
collect their personal info. It shows that common practice where Meta says one thing in its public-facing comments to Congress and other regulators, while
internally it says something else.”
</item 43>

<item 44>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
On Twitch, debate streams between creators across the political spectrum are wildly popular, and between May 2021 and May 2022, the site’s Politics tag tripled
in viewership. The platform itself is a haven for some figures on the far-right who have since been kicked off of YouTube.

Republican politicians, however, have failed to establish the rapport with young voters that their Democratic counterparts have. While X, the site previously
known as Twitter, has become a conservative incubator, Republican politicians haven’t taken advantage of the platform the way far-right influencers have.

That gap in digital fluency is most apparent in the way politicians approach new platforms. In 2020, Ocasio-Cortez encouraged viewers to vote in the upcoming
presidential election by inviting the most popular streamers to play the pandemic’s most popular game on her newly launched Twitch channel.
</item 44>

<item 45>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Perhaps we should think of it as self-parenting.

Good groups for elders

Age UK has a database of social activities and groups for older folk

The Walking Football Association keeps keen amateur footballers playing long into their 50s and 60s

Action for Elders offers social and exercise programmes

The Centre for Ageing Better provides information on working and living as an older person

u3a, a charity collective, provides local opportunities for people no longer in work to acquire new skills and knowledge

Annabel Streets is the co-author of The Age-Well Project: Easy Ways to a Longer, Healthier, Happier Life (Piatkus) and co-founder of The Age-Well Project
</item 45>

<item 46>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
And these actions reportedly don’t cross between platforms, meaning an Instagram account being disabled doesn’t flag associated or linked Facebook or other
accounts.

Zuckerberg testified to Congress in March of 2021 that “if we detect someone might be under the age of 13, even if they lied, we kick them off.” (And “they lie
about it a TON,” one research director said in another quote.) But documents from the next month cited by the lawsuit indicate that “Age verification (for under
13) has a big backlog and demand is outpacing supply” due to a “lack of [staffing] capacity.” How big a backlog? At times, the lawsuit alleges, on the order of
millions of accounts.

A potential smoking gun is found in a series of anecdotes from Meta researchers delicately avoiding the possibility of inadvertently confirming an under-13
cohort in their work.

One wrote in 2018: “We just want to make sure to be sensitive about a couple of Instagram-specific items.
</item 46>

<item 47>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Sarah Michelle Gellar has taken umbrage with Roblox after her son’s account was hacked, forcing her to cancel her credit card.

The Buffy the Vampire Slayer star, 46, took to Instagram on 4 December after her son’s Roblox account was allegedly hacked.
</item 47>

<item 48>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
Hollywood is a tough place to raise kids, prompting some celebrities to take a tough-love approach to parenting.

Stars like Arnold Schwarzenegger, who admitted to being like a "drill instructor" when his kids were young, and Reese Witherspoon, who recently said she wants
kids to deal with failure more directly, have shared their harsher parenting styles in interviews.

Others, like Ashton Kutcher and Mila Kunis and Kristen Bell and Dax Shepard, are focused on keeping their kids grateful for growing up in famous families with
wealth and privilege at their fingertips.

Here's a look at a few celebrity parents focusing on firmer parenting.

Arnold Schwarzenegger

Arnold Schwarzenegger, who shares four children with ex-wife Maria Shriver and also shares a son with Mildred Baena, the family's former housekeeper, has a
disciplined approach to parenting, recently admitting he had a "drill instructor" approach when his kids were young.
</item 48>

<item 49>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
But now, as he's preparing for a return to television and focusing so much on parenting, things seem to be looking up.

Fox News Digital takes a look at other celebrity fathers who have raised or are raising their children on their own.

John Travolta

John Travolta and Kelly Preston were married in 1991, and they had three children together: Jett, who died at 16 in 2009; Ella, 22; and Benjamin, 13. Preston
passed away in 2020 after battling breast cancer.

In 2021, Travolta appeared on Kevin Hart's interview show "Hart to Heart" and shared an intimate conversation he had with Benjamin about the loss of his mother,
recalling, "(Ben) said to me once, 'Because mom passed away, I'm afraid you're going to.' I said, 'Well, it's a very different thing.' And I went through the
differences about my longevity and her limited life."
</item 49>

<item 50>
Blue Halloween buckets for autism: What they mean and why they're sparking controversy (FOX News - Lifestyle, 2023-10-31T20:13:41+00:00)
Kelley Coleman, Los Angeles-based author of the upcoming book, "Everything No One Tells You About Parenting a Disabled Child," echoed this sentiment,
emphasizing to Fox News Digital how Halloween should "always be about your child."

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

For parents considering using a blue bucket, Coleman — who is also the mother of an autistic son — advised others to take their children's safety, comfort and
privacy into consideration.

"Especially for children trick-or-treating without parents directly at their side — is it the safest option to have your child carrying a bright indicator of
their disability?" she asked.

"For children who prefer privacy, would they want that information broadcasted? For children who prefer to share their neurodivergence, perhaps this is
something they are proud to display."

The conversation should be between child and parent, Coleman stressed, regardless of communication level, and should "center their experience and preferences."
</item 50>

<item 51>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
While celebrities like Madonna, Paris Hilton, and Selena Gomez attended the festivities, Spears’ close family – her mother Lynne, father Jamie, sister
Jamie-Lynn, and her two sons – were not present at the nuptials.

Although their marriage last only 14 months, with Asghari filing for divorce in August this year, the actor and former dancer was previously praised by fans
over his continuing support for Spears amid her conservatorship and custody battle.

In August 2022, Federline claimed during an interview with ITV that their teenage sons found it “tough” seeing their mother sharing nude photos online, saying:
“I can’t imagine how it feels to be a teenager having to go to high school.”

Spears hit back at her ex-husband in a statement shared to her Instagram Stories responding to Federline’s “hurtful” comments.
</item 51>

<item 52>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
If Tasha was here, someone could share this.' But yeah, we’re doing all right, you know?"

He said, "The thing Tasha and I really wanted to instill in them was manners. That may sound like such a basic thing, but I’ve heard so many adults say, 'Oh, my
God, your sons — they look you straight in the eye. They’re very polite and mannered.' It makes me proud. And it can get you through a lot, in a way. Just
showing respect for your fellow man."

LIAM NEESON'S ‘RETRIBUTION’ ACTION HERO ROLE LATEST IN STORIED CAREER MARKED BY LOVE AND LOSS

Neeson also admitted to "drinking too much" after losing his wife. In another 2014 interview, this one with "60 Minutes," he said that grief sometimes hit him
"like a wave. You just get this profound feeling of instability."
</item 52>

<item 53>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It may be over a decade since Britney Spears and Kevin Federline ended their marriage, but the former couple continue to have their ups and downs when it comes
to co-parenting their two teenage sons, Sean Preston and Jayden.

Ahead of the release of the pop star’s memoir, The Woman in Me, which is due for release on 24 October, fans are anticipating Spears will share new details
about her relationship with her second husband, Federline.
</item 53>

<item 54>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
At the time, her representative also confirmed to People: “Yes, she’s single.”

The news of the breakup came asTMZ alleged that Lucado had cheated on Spears, with claims that her father had purchased a video of the infidelity incident. The
publication later alleged that Lucado denied the cheating allegations, with claims that he was seeing the other woman while he and Spears were broken up.

Despite their seemingly rocky history, Lucado showed his support for his ex in a 2016 interview with theNew York Times about her conservatorship. Speaking to
the publication, he said: “If anyone knew the real Britney, they would know that she would rather be remembered for being the great mother she is rather than
the artist she is.”

The publication also noted that Lucado denied the infidelity claims from Spears’ father, before he added: “And if anyone could see her interactions with her
kids, they would know that there is no need for a conservatorship over Britney’s personal life.”
</item 54>

<item 55>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Will Smith has spoken out about his “tumultuous” relationship with his wife, Jada Pinkett Smith, while speaking to a crowd of fans in Baltimore, Maryland.

The 55-year-old actor took the stage at the Enoch Pratt Free Library on 18 October, as he made an appearance at a press event for his wife’s book, Worthy,
alongside their two children – Jaden, 25, and Willow, 22.
</item 55>

<item 56>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
CHARLIE SHEEN'S ‘SURREAL’ TV RETURN COMES AFTER HE COMPARED DRUG, ALCOHOL ADDICTION TO ‘DEMONIC POSESSION’

Mueller's rep declined to comment on the situation to Fox News Digital.

Sheen, who also has three daughters — one with a high school sweetheart and two with ex-wife Denise Richards — called his sons "really cool, really smart and
really funny," but admitted they do have a bit of a problem "worshiping their devices."

He laughed, "Although on the flip side, when they're doing that it gives me a little time to not be dragging them all over the city. But I also feel like the
screens detract them from having other opportunities to expand their minds in other areas."

Sheen went through his own period of addiction several years ago — Richards famously took the twins in at one point when Sheen and Mueller were both deemed
incapable of caring for them.
</item 56>

<item 57>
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
</item 57>

<item 58>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
In this way, Meta goes through great lengths to avoid meaningfully complying with COPPA, looking for loopholes to excuse its knowledge of users under the age of
13 and maintain their presence on the Platform.

The other complaints in the lengthy lawsuit have softer edges, such as the argument that use of the platforms contributes to poor body image and that Meta has
failed to take appropriate measures. That’s arguably not as actionable. But the COPPA stuff is far more cut and dry.

“We have evidence that parents are sending notes to them about their kids being on their platform, and they’re not getting any action. I mean, what more should
you need? It shouldn’t even have to get to that point,” Bonta said.

“These social media platforms can do anything they want,” he continued. “They can be operated by a different algorithm, they can have plastic surgery filters or
not have them, they can give you alerts in the middle of the night or during school, or not.
</item 58>

<item 59>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 59>

<item 60>
Bride defended after asking mother to walk her down the aisle instead of stepfather (The Independent - Life and Style, 2023-11-27T18:21:04+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

A bride-to-be has been defended after choosing her mother to walk her down the aisle instead of her stepfather.

In a recent post shared to the popular “Am I The A**hole?” Reddit forum, the mother – who goes by the username u/PopShort7064 – asked if she was in the wrong
for agreeing to walk her child down the aisle, in addition to doing a mother/daughter dance at the wedding.
</item 60>

<item 61>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
and Sarah Michelle Gellar

"Buffy the Vampire Slayer" star Sarah Michelle Gellar and husband Freddie Prinze Jr. share two kids together and have been married for more than 20 years.

In a 2021 interview with Us Weekly, Prinze gave some details on how they parent their kids, now ages 13 and 11.

"We are strict as hell," the "I Know What You Did Last Summer" star told the outlet. "Look, I don’t believe in whooping kids. I’ve never whooped mine. My mom
whooped me. They were, like, preventative whooping, so I know how to be strict."

Prinze added that Gellar also knows how to be strict and has "100 rules" for their kids.
</item 61>

<item 62>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
I think even swifter than we realize.” The war in the Middle East may even be the tipping point, he theorized, as it’s now “abundantly clear” that we need
something better to figure out the world than the platforms we have today.

The founder, as you may recall, notably resigned from Reddit’s board in 2020 over differences of opinion on moderation and wanting to crack down on communities
about violence and hate. It was a moment where he seemed to be reckoning with what his platform had wrought. At the time, he asked for his board seat to be
replaced by a Black board member. The company agreed, appointing its first Black board member with Y Combinator partner Michael Seibel.

Reddit also later banned several toxic communities, including r/donaldtrup following violence at the U.S. Capitol, and Ohanian says that the site has “gotten
demonstrably better,” since, as well as better as a business.
</item 62>

<item 63>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Republicans still don’t know how to talk to young voters online Vivek Ramaswamy struggles to gain an edge in the face of TikTok trolls

In an appeal to younger voters, Republican presidential candidate Vivek Ramaswamy — who proposed raising the voting age to 25 — launched his TikTok presence
with an endorsement from Jake Paul, the YouTuber turned boxer who built a content empire by marketing to children.

Ramaswamy is one of the only Republican politicians making an effort to connect with Gen Z and young millennials, a demographic that overwhelmingly supported
Democrats in the midterm elections. Despite the popularity and growing influence of far-right creators online, Republican candidates have historically failed to
engage young voters on social media, if they try at all.

While Democratic politicians like Rep. Alexandria Ocasio-Cortez and Sen. John Fetterman’s social media campaign strategies set the blueprint for politicians
seeking internet fame, Republicans have neglected to adopt the digital fluency required to secure the youth vote.
</item 63>

<item 64>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
“These newest features are part of an ongoing, multi-year effort to continually evolve and advance safety on Discord.”

At the same time, Discord is introducing a new warning system for people who violate its policies. Outside of incidents involving the most “extreme” violations,
the company is moving away from permanent bans. It’s doing so under the belief that most users will choose to be better online citizens given the chance and
proper guidance.

In practice, the system will notify a person when they’ve violated one or more of Discord’s policies and detail the restrictions on their account. It will also
link out to the company’s Terms of Service, Community Guidelines and appeal mechanism. A new “Account Standing” tab within the settings menu will allow users to
see all their current and past policy violations.

“We think we’ve built the most nuanced and proportionate reporting system,” Badalich told Engadget, adding the company hopes other platforms will look to what
Discord has created for inspiration related to their own enforcement efforts. “We believe people, especially teens, have the capacity to grow.”
</item 64>

<item 65>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
ARNOLD SCHWARZENEGGER PRAISES DAUGHTER KATHERINE’S PARENTING, REVEALS WHY GRANDKIDS LOVE COMING TO HIS HOME

The 76-year-old also shared similar tough-love approaches with his eldest son, Patrick.

Schwarzenegger said that when he was 9, he threw his mattress outside after Patrick didn’t make the bed.

"I opened up the door to the balcony, picked up the mattress and threw it down with the bedsheets, the pillows, everything. I said, 'Don't ever make someone
come in and clean your room, clean your shower or make your bed,'" he told People. "I said, 'Because I taught you how to make the bed.'"

He also battled over shower time with Patrick, feeling he was taking too long, and came up with a plan to limit them by installing a timer, similar to ones he’d
used in Munich.
</item 65>

<item 66>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
And I went through the differences about my longevity and her limited life."

JOHN TRAVOLTA HONORS LATE WIFE KELLY PRESTON ON MOTHER'S DAY WITH SWEET THROWBACK VIDEO

He continued, "I said, 'Ben, you have always loved the truth, and I'm going to tell you the truth about life. Nobody knows when they are going to go or when
they are going to stay. Your brother left at 16. Too young. Your mother left at 57. That was too young. But who's to say? I could die tomorrow. You could.
Anybody can. So let's look at it like it's part of life. You don't know exactly. You just do your best at trying to live the longest you can."
</item 66>

<item 67>
YouTube influencer who gave parenting advice pleads guilty to horrific child abuse (Fortune, 2023-12-18T22:35:52+00:00)
Under Utah law, second-degree aggravated child abuse can be charged if that person knowingly or intentionally inflicts serious physical injury to a child or
causes or permits another to inflict serious physical injury to their child. Each charge carries a sentence of one to 15 years in prison.

Winward Law said in a statement Friday that the abuse occurred while Franke was influenced by a relationship counselor who led her to “a distorted sense of
morality.”

“Ruby Franke is a devoted mother and is also a woman committed to constant improvement,” Winward Law said in a statement. Franke initially believed that her
co-defendant Jodi Hildebrandt “had the insight to offer a path to continual improvement,” but said that Hildebrandt “took advantage of this quest and twisted it
into something heinous.”

In the plea agreement, Franke admits that she tortured her son from May 22 through Aug. 30 by forcing him into hours of physical tasks, summer work outdoors
without adequate water and “repeated and serious sunburns” that blistered.
</item 67>

<item 68>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
It won’t always be right, though. But it becomes the epicenter of where the conversation is. And then I’ll think what percentage of our population really wants
to earnestly take the breath and say, let me stop doomscrolling, and let me just wait until people can do the work, synthesize it and then help me react?” he
continued.

“We are also so plugged into all these storylines, whether it’s from traditional media, whether it’s from user-generated — someone on their phone, you know,
posting to a Telegram group. We are overwhelmed and overloaded, and it’s unfortunately appealing to the worst parts of a lot of our instincts,” Ohanian added.

In part, some of the issues around how social media platforms developed had to do with how the companies were originally developed. Ohanian, for example, shared
that Reddit grew out of his running of a forum site in college, when he believed that online community felt as real as offline.
</item 68>

<item 69>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Influencer marketing agencies on both ends of the political spectrum are ramping up their recruitment faster than the Federal Elections Commission can regulate
the industry. This year, the conservative agency Influenceable has been recruiting Gen Z creators to rally behind far-right politicians and parrot GOP talking
points, without disclosing their pay. The tactic irked some Republicans, the Texas Tribune reported, including a Texas state representative who called for an
investigation into the company.

Given the resistance to Republican politicians in online spaces that attract young people, it’s unsurprising that candidates may rely on shadowy agencies like
Influenceable to do the work for them. Republican politicians have a reputation for botching even the most straightforward digital campaigns. In May, Florida
Gov. Ron DeSantis launched his presidential campaign on Twitter Spaces in an audio conversation with Elon Musk. The conversation started late and was so riddled
with technical issues that it ended after just 21 minutes. Critics on both the right and the left described the launch as a disaster.
</item 69>

<item 70>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
You just get this profound feeling of instability." He stopped drinking altogether in 2013.

Micheál and Daniel, now 28 and 27, are both actors. Micheál took on his mother's surname of Richardson, something Neeson said was "the right thing" to do.

"I think it was a lovely homage, a nice gesture and he's, you know, he's not saddled with my last name which, I have a certain celebrity status I guess," Neeson
told Andy Cohen in 2020. "I'd hate for him to be constantly asked, 'Oh, are you Liam Neeson's son?' So, it was a lovely gesture. Natasha's family, mother and
sisters, were very touched by it, as indeed I was, too."

Kevin Federline

Kevin Federline met Britney Spears in 2004 at a nightclub, and months later they were married.
</item 70>

<item 71>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Critics on both the right and the left described the launch as a disaster.

Conservative organizations have proven especially out of their depth when facing the wrath of extremely online social media users, who mobilize trolling for
social justice. In 2020, TikTok users reserved hundreds of tickets for a Trump rally and never showed up, leaving the president to face swaths of empty seats.
When a Texas anti-abortion group opened an anonymous tip form to enforce the state’s ban on abortion after six weeks, Gen Z activists flooded the site with
Shrek porn. This year, TikTok and Twitter users shut down the Missouri attorney general’s tip form for reporting clinics that provide gender-affirming care.
Within days of launching, the site was spammed with fanfiction, satirical anecdotes about kids getting “transed” and fanfiction. The attorney general’s press
secretary blamed the site’s downfall on activists “hacking the system.”
</item 71>

<item 72>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
There’s also communication where grandma and grandpa are sitting at the kitchen table, and I think AR starts to support that vision of some people are on VR
devices, some people are on AR devices. You can either put grandma and grandpa in the chair, or you can go to the favorite family destination. So I think it’s
very interesting.

We’re going to have time for Q&A in a few minutes, so get your questions ready. We’ll have time for three or four questions.

You and I, a few months ago when we did the interview for Decoder, we talked a lot about AI and this kind of analogy to... I don’t know if people have seen the
last season of Westworld. The main character has this job where she just goes in and talks to a computer and creates virtual worlds as a narrator. And you said
you see that happening on Roblox in the not-too-distant future. You all talked a little bit more about this at RDC a couple of weeks ago.
</item 72>

<item 73>
Martin Scorsese gets quizzed by his daughter on internet slang (The Independent - Life and Style, 2023-10-10T14:00:16+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Martin Scorsese has put his knowledge of internet slang to the test in a new TikTok challenge posted by none other than his daughter, Francesca Scorsese.

In a TikTok posted by Francesca on Thursday 5 October, the father-daughter duo appeared on camera while the legendary director’s daughter explained that she was
going to quiz him on popular internet slang. “I’m going to ask you to guess what specific slang terms mean,” Francesca told her father, 80.
</item 73>

<item 74>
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
</item 74>

<item 75>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Sly

Where to watch: Available to stream on Netflix

Genre: Documentary

Run time: 1h 35m

Director: Thom Zimny

Cast: Sylvester Stallone, Arnold Schwarzenegger, Quentin Tarantino

This documentary takes a close look at the life of one of the great American movie stars and film writers: Sylvester Stallone.

Nyad

Where to watch: Available to stream on Netflix

Genre: Biographical sports drama

Run time: 2h 1m

Directors: Jimmy Chin, Elizabeth Chai Vasarhelyi

Cast: Jodie Foster, Annette Bening, Rhys Ifans

Nyad tells the (questionably) true story of swimmer Diana Nyad, who swam from Cuba to Florida at 64 years old, among many other swimming accomplishments.
</item 75>

<item 76>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Even if Jake Paul was less despised online, endorsements aren’t as valuable as they used to be. A paper published in the International Journal of Communication
this year reported that mobilizing influencers to build support for political causes is more effective than using their endorsements to gain votes. Blatant
endorsements lack personal connection, and create an “authenticity gap.” Authentic creators are trustworthy, and in campaign strategy, that’s more valuable than
the size of their following.

Martin Riedl, a University of Tennessee, Knoxville professor who studies social media and co-authored the paper, said that society tends to reward public
figures for speaking out on social justice issues because there’s more “situational awareness.”

“If you use influencers in your campaign, it’s important that they can authentically believe in what you promote,” Riedl said. “And if that’s not the case, that
makes it really difficult for people to take your campaign seriously.”

Authenticity reigns

Facebook ads, celebrity endorsements and campaign trail rallies aren’t enough to engage voters online.
</item 76>

<item 77>
Cavefish provide clues to the keto diet’s effect on autism-like behavior (Advanced Science News, 2023-11-01T08:00:00+00:00)
They would follow each other in groups and ceased going round in circles. There were some other behaviors, such as attention to a specific task and sleeping,
that were unaffected, but overall the results were promising and according to Yoshizawa, suggest dopamine could be key to how the diet affects behavior.

“We suspect that due to this behavior variation, probably the target of the ketogenic diet is the dopaminergic system,” he said. The challenge now is teasing
out all the complex factors that may be involved.

Diet, environment, and genes – a complex recipe

According to Yoshizawa, there are two plausible ideas as to how the ketones produced by a ketogenic diet are acting on behavior. The first involves the
mitochondria, which use either carbs or fat to produce energy in our cells, and the other involves epigenetics, which simple refers to any non-genetic influence
which turns genes on and off.

Ketones are known to create detectable increases in gene expression in cells.
</item 77>

<item 78>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Last year, Cain told Fox News Digital that the decision to raise his son on his own "affected my career like I can't even explain. I turned down being one of,
if not the highest-paid actor on television, for a show that ended up going six years."

CLICK HERE TO GET THE FOX NEWS APP

"The contract was very attractive," he said. "But I was in the middle of a custody dispute, so I could either be a father or take that job. It took me a split
second, not even a split second."

Having a father in a child's home is something Cain called "hugely important," and he added, "I would never change what I've done in terms of being a father
versus a career."
</item 78>

<item 79>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce’s previous comments about having children have sparked controversy amid his ongoing romance with Taylor Swift.

The Kansas City Chiefs player, 34, first made the remarks about starting his own family during a February 2023 episode of his and his brother Jason Kelce’s
podcast, New Heights. The episode resurfaced after a source claimed to Yahoo Entertainment that Swift and Travis Kelce “have talked about kids” within the next
year.
</item 79>

<item 80>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
They welcomed two sons together, Preston and Jayden, before divorcing in 2007. At the time of the divorce, they split custody, but a few months later, Federline
would receive sole physical custody because of what a judge called Spears' "habitual, frequent and continuous use of controlled substances and alcohol."

In 2008, when Spears began experiencing trouble with her mental health, Federline was awarded sole legal custody as well. Spears was given visitation rights. In
her recently released memoir, "The Woman in Me," she claimed that she agreed to her conservatorship for her kids.

"Because I played by the rules, I was reunited with my boys," Spears explained.

She eventually gained more custody, though Federline has remained the kids' primary caregiver. They have lived with him since the divorce. Earlier this year,
they moved to Hawaii with Spears' approval.

After years of getting along, some tension began to show in 2022.
</item 80>

<item 81>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
In a recent interview with People while promoting his new book, he recalled a moment when his eldest daughter, Katherine, brought over her 3-year-old daughter,
Lyla, and saw the lesson he passed down.

"Katherine comes over with Lyla, and she says, 'Lyla, I told you already not to put the shoes there. Keep your shoes on, or you put them away, but you don't
leave them there by the stand in front of the fireplace because you know what Daddy did? When I left my shoes there twice? The third time, he burned them in
front of me and I cried,'" he said.

Schwarzenegger said the story was "absolutely" true, and he took pride in knowing that Katherine "uses the same methods, which she cried over, and she
complained about" with Lyla as well as her other daughter, Eloise, both of whom she shares with husband Chris Pratt.
</item 81>

<item 82>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
His argument essentially was that the improvements and safety features Meta was implementing were not enough and not effective.

However, a policy position like the one Meta announced today is not something that would have been rushed out in a matter of days as a PR response to Bejar’s
claims, but something Meta has been stewing on for some time. After all, the app stores already have age guidelines, so it would seem to follow that they should
also enforce them, if enforcement is to be regulated — or that seems to be Meta’s thinking.

If anything, the call to bring the app stores into the fight is a response to the lack of action in Congress to pass online child safety regulations, like the
hotly debated KOSA (the Kids Online Safety Act) leaving U.S. states to individually create laws due to a void of federal guidelines.

Utah, for instance, passed a measure that will require social networks to give Utah parents access to their children’s posts, messages and comments, and would
block social media access during certain hours.
</item 82>

<item 83>
YouTube demonetizes popular content creator SSSniperwolf after doxxing accusations (Polygon, 2023-10-25T18:18:06+00:00)
What is ‘reaction content’ and why is it so controversial?

Reaction content is an umbrella term that applies to a content creator responding to or riffing on an existing piece of media. Reaction content has been
controversial for a long time; in 2016, the Fine Brothers made an infamous attempt to copyright their “React” videos, which was met with near unanimous
criticism. In August, the conversation reignited as popular creators like Félix “xQc” Lengyel “reacted” to long-form content with very little (if any) original
input or transformative commentary.

How are Jacksfilms and SSSniperwolf involved in the reaction content debate?

Douglass has made content on YouTube since 2006, primarily focusing on comedy videos. In the past, he has called out “reaction” content that he says fails to
meet the bar for fair use, and has even made parody videos reacting to reaction content.
</item 83>

<item 84>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Some CEOs get a pass on things like having kids with direct reports, but not all.

Altman also has three siblings, and his younger sister Annie has publicly accused him of abuse. We have no way of evaluating these allegations, which involve
private matters.

Our read on the board’s language in dismissing Altman, however, is that it was not a legal or personal problem that provoked the action, but a professional or
business one.

We probably won’t know the full truth on this for a long time, as the characters in the drama are likely to be NDA’ed up. Per various whispers and leaks, an
all-hands meeting about the situation this afternoon didn’t produce any revelations beyond banal reassurances that the company is fine and they’ll get a fresh
CEO soon. Expect to hear a lot of rumors before we hear the real thing.
</item 84>

<item 85>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
“The amount of media and content that we consume, political and cultural, where people get their information … It’s getting more and more intertwined,” Henry
said. “To be effective ideologically, when it comes to campaigns and these wins that we want, we have to understand how these ecosystems work, and be
strategically using them or else we risk being left behind.”

Engaging with voters online requires more than just working with popular creators. In Ramaswamy’s case, an endorsement from Jake Paul only drove animosity from
TikTok viewers. While his older brother, Logan Paul, has made the occasional social commentary on his podcast, the younger Paul has rarely engaged with politics
or social issues. Jake Paul is generally disliked online for the running list of allegations against him, including sexual assault accusations.

The Paul brothers have a reputation of promoting anyone and anything for a paycheck, and when Jake Paul posted a political endorsement out of the blue, viewers
immediately questioned how much Ramaswamy paid him.
</item 85>

<item 86>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
SARAH MICHELLE GELLAR, FREDDIE PRINZE JR REVEAL SECRETS BEHIND THEIR LONG-LASTING MARRIAGE

"They know they can’t break [those rules]," he said. "Friendships come and go. I tell my kids all the time that family is forever. So, we have rules, and
they’ve got to follow [them]."

Gellar told Us Weekly in 2020 that as parents their "expectations are a little higher than most."

"I think [our children] know what the rules are," she said at the time. "We have [family dinner] as many nights as we can. We have no phones at the table. We
sit, we all have dinner together."

Ashton Kutcher and Mila Kunis

Ashton Kutcher and Mila Kunis have been married since 2015 and share two children, daughter Wyatt, 9, and son Dmitri, 6.
</item 86>

<item 87>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
(The Justice Department ultimately concluded its investigation without charging Gaetz.)

Looks like Matt Gaetz foray into streaming on Twitch is working out pic.twitter.com/S4GEDbgu8v — The Serfs (@theserfstv) September 30, 2022

Platform culture matters

To engage with users online, politicians must understand the culture of the platform. The streamers who appeared on Ocasio-Cortez’s stream brought their own
fans, who may not have been politically engaged at all before their favorite creator introduced it to them. As a regular gamer herself, the representative is
also up to date on the most popular games on Twitch; in 2020, it was “Among Us,” but in her most recent stream, she played the cooperative puzzle game “Pico
Park.” Gaetz, on the other hand, fumbled his launch by treating his stream like a podcast recording, limiting the back-and-forth banter with viewers that makes
Twitch so engaging.
</item 87>

<item 88>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I think you made a prediction at RDC a couple of weeks ago about dating. You think people are going to be dating in Roblox.

It was really fun when we made this prediction because we were very careful on that slide. And then you saw the 17-plus people ID validated in 17-plus
experiences.

So parents don’t have a heart attack.

Yeah, yeah, yeah, given our history of safety and civility and the focus on that. But ultimately, what’s really interesting about the dating market, there’s
probably a third of the population that won’t go on Bumble or Tinder or Hinge or whatever just because of awkwardness. In an immersive 3D avatar-type
communication where you can be Shrek and I can be whoever I want to be, there’s actually a certain way to... I’ll be Donald Duck.

Okay. [Laughs]

There’s actually a little bit of a breakdown of the friction, of the fear of a video call, so I actually do believe that’ll happen.
</item 88>

<item 89>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
The former employee had provided to news outlets a treasure trove of documents that appeared to indicate Meta understood the harms it was causing — including
things like body image issues among teens — but didn’t take action. Instagram head Adam Mosseri was later hauled before Congress in December 2021 to defend the
app’s teen safety record, but so far, legislators have not come to any decision about how to regulate teen usage of these platforms.

Instead, Meta began regulating itself, adding new defaults and features that would restrict teens’ access to content on its apps, protect their privacy and
limit ad targeting to teens, as well as introducing parental controls.

In more recent weeks, a second Meta whistleblower, Arturo Bejar, has come forward to express concerns that Instagram’s approach to protecting teens wasn’t
working to keep them safe from sexual predators and unwanted sexual advances and harassment. Hired as a consultant on the matter, Bejar eventually blew the
whistle on Meta after seeing issues remain unresolved following years of work.
</item 89>

<item 90>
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
</item 90>

<item 91>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
The lawsuit argues that “Meta does not obtain—or even attempt to obtain—verifiable parental consent before collecting the personal information of children on
Instagram and Facebook… But Meta’s own records reveal that it has actual knowledge that Instagram and Facebook target and successfully enroll children as
users.”

Essentially, while the problem of identifying kids’ accounts created in violation of platform rules is certainly a difficult one, Meta allegedly opted to turn a
blind eye for years rather than enact more stringent rules that would necessarily impact user numbers.

Meta, for its part, said in statements that the suit “mischaracterizes our work using selective quotes and cherry-picked documents,” and that “we have measures
in place to remove these [i.e. under-13] accounts when we identify them. However, verifying the age of people online is a complex industry challenge.”

Here are a few of the most striking parts of the suit.
</item 91>

<item 92>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
After years of getting along, some tension began to show in 2022. Spears and Federline both shared negative posts on social media about the other, which they
both deleted. Soon after, Preston and Jayden did a rare interview with ITV to discuss the situation.

While Jayden clarified that there was "no hate" involved towards anyone, he said that "it will take a lot of time and effort" to fix their relationship with
their mother. He clarified, "I 100% think this can be fixed. It's just going to take a lot of time and effort. I just want her to get better mentally. When she
gets better, I really want to see her again."

In a message directly to Spears, he said, "I love you a lot, I hope for the best for you. Maybe one day we can sit down like this and talk again."

LIKE WHAT YOU’RE READING?
</item 92>

<item 93>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
I want to know who they’re with, where they’re going. Even now that they’re driving, I want them to text me when they arrive and when they’re heading home."

LIKE WHAT YOU’RE READING? CLICK HERE FOR MORE ENTERTAINMENT NEWS

Bure explained that they "work hard to keep our communication open and talk through any situation" and they are "always willing to listen."

"But I don’t always say yes," she added. "My goal as a parent is not to make my kids happy but to guide them to be respectful, curious, responsible, resilient,
kind, giving and thoughtful adults."

NATASHA BURE PRAISES MOM CANDACE CAMERON FOR HER FAITH, BEING 'BOLD' AMID BACKLASH

Kristen Bell and Dax Shepard

Kristen Bell and Dax Shepard share two daughters together, Lincoln, 10, and Delta, 8, and have been married for 10 years.
</item 93>

<item 94>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

Charlie Sheen is speaking out about his current experience with fatherhood.

The actor claims that he is currently raising his two youngest children, 14-year-old twins Max and Bob, on his own. As he explained to People, most of his time
lately has been spent on "doing single dad stuff."

The boys' mother, Brooke Mueller, has struggled with drug addiction for several years. He said that recently she "has been trying to figure some stuff out on
her end, so she's not in the picture too much right now."
</item 94>

<item 95>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
“U.S. states are passing a patchwork of different laws, many of which require teens (of varying ages) to get their parent’s approval to use certain apps, and
for everyone to verify their age to access them,” she wrote. “Teens move interchangeably between many websites and apps, and social media laws that hold
different platforms to different standards in different states will mean teens are inconsistently protected,” Davis said.

Meta’s proposed “better way” of requiring parents to manage a teen’s app downloads pushes the burden back to the app stores and to parents, who often today do
not monitor or manage their teens’ smartphone use. But while it’s true that the app stores and smartphone makers would know the ages of their users, requiring
parents to approve apps is the equivalent of overriding parental discretion and choice.

Other entertainment ratings — like those for TV, movies or video games — are meant to be guidelines for parents, not laws. Meta’s position that apps are somehow
different, then, is a fairly extreme position to take.
</item 95>

<item 96>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
According to TechCrunch, its millions of users range between ages eight and 18, although its key demographic is between nine and 15 years old.

(Instagram / Sarah Michelle Gellar)

Many social media users on X, formerly known as Twitter, were surprised by Gellar’s unexpected feud with the online gaming platform.

“This is the most important beef of 2023,” one person said, in response to Gellar’s Instagram Story post.

“Buffy vs Roblox is where all this Millennial vs Gen Z discourse has been heading,” another user joked.

While one user agreed that “being hacked on Roblox is life ruining,” someone else wondered why Gellar’s 11-year-old son was using his mother’s credit card in
the first place. “Oh please. That’s not that bad,” they said. “And I don’t know why parents let their children use their debit/credit cards on games, like, make
them pay themselves!”
</item 96>

<item 97>
YouTube influencer who gave parenting advice pleads guilty to horrific child abuse (Fortune, 2023-12-18T22:35:52+00:00)
“She was also repeatedly told she was evil and possessed, the punishments were necessary for her to be obedient and repent, and these things were being done to
her in order to help her,” the plea agreement said. The girl “was convinced” what her mother said was true, the agreement said.

Franke and Hildebrandt were arrested on Aug. 30 after Franke’s 12-year-old son escaped from Hildebrandt’s house in the southern Utah city of Ivins and asked a
neighbor to call police, according to the 911 call released by the St. George Police Department.

The boy was emaciated and had duct tape around his ankles and wrists but wouldn’t say why, the caller reported.

“I think he’s been … he’s been detained,” the caller said, his voice breaking up. “He’s obviously covered in wounds.”

The boy and Franke’s daughter, who was also found at Hildebrandt’s house, were taken to the hospital. Eventually, Franke’s four youngest children were taken
into state custody.
</item 97>

<item 98>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Accept and continue The BBC is not responsible for the content of external sites. End of instagram post by cadaea

But not everyone is positive.

Once upon a time, Activision games Crash Bandicoot and Spyro the Dragon were PlayStation exclusives, and some fans don't want to see a permanent switch to
Microsoft somewhere down the line.

It's even led some fans to make petitions calling for Microsoft to keep the games playable on all consoles in perpetuity.

What does it mean for the UK?

Activision Blizzard alone has studios in London, Guildford and Warrington. The business also owns King, the Stockholm and London-based makers of Candy Crush
Saga.

Image source, Getty Images Image caption, Activision Blizzard itself owns many developers, including the maker of Candy Crush Saga

Altogether this deal means more UK studios coming under the control of Microsoft.

Ukie, the body that represents games companies, told the BBC that this kind of international investment was "a crucial part" of the UK industry.
</item 98>

<item 99>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
Meta wants to shift the burden of monitoring social media usage among teens back to the app stores — and to parents. In a blog post published today, Meta’s
global head of Safety, Antigone Davis, argues that parents should be responsible for approving their teens’ app downloads and staked Meta’s position in
supporting federal legislation that would require parental approval for app downloads for users under the age of 16.

Guiding its reasoning, Meta pointed to recent Pew research that indicated that 81% of U.S. adults were in favor of requiring parental consent for teens to
create social media accounts. While this may speak to popular opinion around parental sentiment, it doesn’t mean that parents have thought through who should be
responsible for preventing or allowing teens’ access to social media, or how those apps should operate to protect teens.

A coalition of 42 states and D.C. are currently suing Meta over its harms to teens and young users, in part referencing findings from Meta whistleblower Frances
Haugen.
</item 99>

<item 100>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
One stated goal, according to the lawsuit, was specifically to “grow [Monthly Active People], [Daily Active People] and time spent among U13 kids.”

It’s important to note here that while Meta does not permit accounts to be run by people under 13, there are plenty of ways it can lawfully and safely engage
with that demographic. Some kids just want to watch videos from SpongeBob Official, and that’s fine. However, Meta must verify parental consent and the ways it
can collect and use their data is limited.

But the redactions suggest these under-13 users are not of the lawfully and safely engaged type. Reports of underage accounts are reported to be automatically
ignored, and Meta “continues collecting the child’s personal information if there are no photos associated with the account.” Of 402,000 reports of accounts
owned by users under 13 in 2021, fewer than 164,000 were disabled.
</item 100>
=== END ITEM id=cffd5d27cac57c96 ===
