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

=== ITEM id=76247df80da1a544 ===
Gold sentences and facts:
Sentence 0: "Abiding with God goes beyond and is more valuable than money, technology and entertainment," said Pastor Bradley, in a series of thoughtful comments when asked to tackle the state of America’s relationship with God.
  Fact 0.0: Pastor Bradley said that abiding with God goes beyond and is more valuable than money, technology and entertainment.
  Fact 0.1: Pastor Bradley made these comments in a series of thoughtful comments when asked to tackle the state of America's relationship with God.
Sentence 1: Preacher, the comic book by Garth Ennis and Steve Dillon — and its subsequent TV adaptation from Sam Catlin, Evan Goldberg, and Seth Rogen — starts with the basic assumption that God is real, and has walked out on the job.
  Fact 1.0: Preacher is a comic book by Garth Ennis and Steve Dillon.
  Fact 1.1: Preacher has a TV adaptation by Sam Catlin, Evan Goldberg, and Seth Rogen.
  Fact 1.2: Preacher starts with the basic assumption that God is real.
  Fact 1.3: Preacher starts with the basic assumption that God has walked out on the job.

Retrieved items:
<item 1>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
With this setup, The Good Fight endeavored to tell the story of Trump-era America as it was written, and while it had its blind spots, it often did a better job
of it than most cable news networks, telling unflinching stories about race in America, right-wing internet trolls, and the outrage economy that drives culture
wars. But it was also one of the most inventive shows on television — any given episode could have animated musical segments explaining geopolitics, stories
about a secret court that Mandy Patinkin runs like a game show, or a cutaway gag ruminating on whether or not Jeffrey Epstein had his penis frozen for
preservation. In this, it was the Star Trek of legal dramas, always different, full of ideas, and gloriously messy. —Joshua Rivera

Also good: Star Trek: Strange New Worlds, the best of a stellar crop of new Star Trek shows.
</item 1>

<item 2>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Bradley said, "Positive thinking is relational, and there is no greater source of joy in our lives than God."
</item 2>

<item 3>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The hardcore football fans are pretty much done with the NFL harping about Travis Kelce and Taylor Swift. Reality TV star Rachel Lindsay, a longtime NFL fan,
recently slammed the “obnoxious” coverage, highlighting the “exhausting” uptick in Swifties obsessing over football. But that’s just one example of how fans are
finding this fixation a little too disrespectful towards the sport.

America’s Favorite Video Today

From the league’s humble beginnings in 1920 to the $18 billion juggernaut that it is today, the ride has been rocky with more than just a few small bumps along
the road. But with the ambitious target that NFL Commissioner, Roger Goodell, has set for 2027, is there a new strategy in the 104-year-old league’s master plan
to dominate the world sporting scene?

Why the ‘Traylor’ saga will be the key to Roger Goodell’s $27 billion target?
</item 3>

<item 4>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Divination and other occult practices are condemned by the Bible numerous times, Reehil noted.

"The very action of using [the Ouija board] has profound spiritual consequences [that are] beyond our control," he said.

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Perhaps the most famous instance of purported demonic possession connected to Ouija board usage was the case of "Roland Doe," a young teenage boy from Maryland,
who underwent numerous major exorcisms in 1949, said Reehil.

Doe's story was adapted into the 1971 book "The Exorcist" by William Peter Blatty, which was then made into the 1973 movie starring Ellen Burstyn and Linda
Blair.

Reehil told Fox News Digital that he has personally seen six cases of demonic oppression that stemmed from Ouija board usage.
</item 4>

<item 5>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 5>

<item 6>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Positive thinking is not creating unrealistic expectations for other people and putting extra stress on them to be perfect."

Bradley said, "Positive thinking is a vital aspect of loving your neighbor, nourishing your mind, discerning between light and darkness, good and evil and right
and wrong."

"Positive thinking leads to taking action and improving situations. Positive thinking brings out the best in the people around you. Positive thinking rejects
excuses, takes responsibility, and overcomes setbacks."

The pastor went on to explain that Jesus brought more positivity than anyone — which is why it's important to keep faith aligned with that practice of positive
thinking.

CLICK HERE TO GET THE FOX NEWS APP

"Jesus exudes a trustworthy positivity that is full of meaning, faithfulness, and transformation," he noted.

"God renews our thinking and vision, empowers us to make intentional choices about our focus and perspective and trains us how to win the battle of our minds,"
he added.
</item 6>

<item 7>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
The U.S. Congress voted to reaffirm "In God We Trust" as the national motto by a bote of 396-6 in 2011.

But faith in God today clearly faces challenges — with society at large likely suffering.

"I believe we are at a crossroads spiritually," said Pastor Bradley.

"God knows us completely and loves us perfectly. It’s good to have trust written on our currency, but what really matters is that it is written on our hearts."

CLICK HERE TO GET THE FOX NEWS APP

"We have wandered away from God in countless ways, including idolatry, materialism, pride and hatred."

He added, "May God have mercy on us in spite of our rebellion."
</item 7>

<item 8>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
Roumie: I've had so many people say they've cultivated a relationship with Jesus through prayer because they heard me talk about the app, or because they
watched "The Chosen" and then they started seeing this pop up in other places.

WHAT IS AN ADVENT AND WHAT DO ITS CANDLES MEAN DURING THIS HOLY SEASON?

And they've gotten introduced to the app and to a more deeply cultivated prayer life — and in some cases it's been absolutely transformative for people.

Some people who've never been to church started going to church. Some people who haven't been to church for 20 years have come back to the church. People have
converted — and all because they've fallen in love with the richness, the depth and the tradition of the Catholic Church.

And obviously [the Hallow app] is authentically Catholic, but it is for all Christians — Christians of all denominations. There's something there for everybody,
which is what makes the app so universally appealing.
</item 8>

<item 9>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
In the past, Poyer’s was filled with posts of other girls, according to Rachel. Now there’s nothing on Poyer’s For You page except football and ayahuasca. She
knows because they have one another’s passwords.

“His attention now is 100 percent on me, his family and his career,” says Rachel, who has more than 4 million Instagram followers, an OnlyFans page and a line
of skincare products.

Some players feel more pressure when the end is closer than the beginning. The Bills have an out in Poyer’s contract after this season. He isn’t stressing about
any of it. His focus is here and now.

Poyer has thought about becoming a football commentator after retirement. But he has more to offer than sports talk. He could talk about why he’s never had a
vaccine, why Aliyah is homeschooled, or how he believes God transcends religions.

He could discuss why he has always thought he might be an alien.
</item 9>

<item 10>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
"Demons lie and impersonate dead people," said Reehil. "When asking a board for information about a deceased person, or a life decision, they are all too happy
to embed themselves into your life. Using an Ouija board is inviting a demon into your life, whether the person has that intention or not."

The Ouija board was first developed in the late 19th century as a parlor game; these were formerly called "talking boards."

At the time, séances and other spiritual practices were quite popular activities.

AS CATHOLIC CHURCH FACES PRECARIOUS CULTURAL TIME, BISHOP ROBERT BARRON OF MINNESOTA MODELS THOUGHTFUL FAITH

The board consists of an alphabet, the words "yes," "no," "goodbye," and the numbers zero through nine.
</item 10>

<item 11>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

How can there be "Joy To the World" when there is so much sorrow on Earth?

How can there be thoughts of sleigh bells jingling, chestnuts roasting on an open fire or Jack Frost nipping at our noses when war rages in Israel and Ukraine,
and deep hatred of God's chosen people continues seething in our nation's streets?

Henry Wadsworth Longfellow, one of America's greatest poets, thought the same exactly 160 years ago.
</item 11>

<item 12>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
Here is more of Fox News Digital's conversation with Roumie about the 25-day prayer challenge during Advent, which started on Monday — and about Roumie's own
faith beliefs.

‘Deep gratitude’

Fox News Digital: In the midst of some of the most trying times today, how do you — and how does anyone — keep a focus on prayer, on God, on a connection with
God? It's very, very easy to get distracted in today's world.

Jonathan Roumie: Yes, and I think that for me, I'm very easily distracted — and technology is one of the things that contributes to that distraction.

But in this case, I have such a deep gratitude to the technology that's arrived in the form of this app — of the Hallow app. I can literally go to my phone and
if I find myself or my mind wandering — or my anxiety building — all I have to do is literally click on the app and just start praying or meditating on one of
the challenges or one of the prayers.
</item 12>

<item 13>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
In the runup to the 2020 election, a small news organization saw an opportunity.

The Epoch Times directed millions of dollars in advertising toward supporting President Donald Trump’s campaign and published dozens of articles parroting his
lies about the election — resulting in huge growth to its audience and its coffers.

The strategy garnered criticism from fact-checking groups and got it banned from advertising on Facebook, but it ultimately paid off — putting the once-fringe
newspaper on a path that perhaps only its leader, who claims to have supernatural powers, could have foreseen.

Today, The Epoch Times is one of the country’s most successful and influential conservative news organizations. It’s powered by Falun Gong, a religious group
persecuted in China, which launched The Epoch Times as a free propaganda newsletter more than two decades ago to oppose the Chinese Communist Party.

Funded through aggressive online and real-world marketing campaigns and big-money conservative donors, The Epoch Times now boasts to be the country’s
fourth-largest newspaper by subscriber count.
</item 13>

<item 14>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
And all the effort is showing.

According to Joe Pompliano, “The NFL will bring in $20 billion in revenue this year, more than the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1
combined.” Coming to the strategy part, a curious mind would perhaps think can they take a leaf out of the NBA’s playbook and reinvigorate its appeal as it aims
to conquer international audiences?

Can the NFL take a leaf out of the NBA’s grisly past and glorious recovery?

The NFL is already the world’s richest league. Calling it an incredible feat would be a gross understatement. Consider this: the English Premier League, which
is broadcast in over 212 territories, has a revenue of just $6 billion, while football games are primarily viewed in America only. However, the NFL does not
just want to stop at $18 billion.
</item 14>

<item 15>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
But nothing really seems to change … A lot of that has to do with human nature."

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Longfellow's poem still bears the truth because it was based on divine reality.

Yes, hate is strong — but God's love is stronger.

Wars do bring death — but God through Jesus Christ has conquered death.

And because God is now "with us," there is hope ... even with a broken heart.

CLICK HERE TO GET THE FOX NEWS APP

And there is triumph even amid tragedy.

This Christmas Day, strain your ears, push aside the din of the culture, the city, the war, the pain … and hear the bells.
</item 15>

<item 16>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 16>

<item 17>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
He has been on a 15-year quest to halt climate change and has already oriented most everything in his life to minimize his own climate footprint and maximize
what he can do to push society to change.

Nothing has been enough.

And so this summer, as extreme heat and rainfall battered many American communities, Kalmus visited Maine searching for something different. He was looking not
for climate solutions, but for new ways to withstand climate change’s harms — and also to make peace with the grief that often feels inescapable for those who
reckon with global warming daily.

climate scientist exercise bicycle environmentalist (Evan Bush / NBC News)

That search brought him to an unusual community called the Possibility Alliance, a homestead where a small group of people is trying to figure out how to live
in a world headed for a breakdown (as they see it).

Its leaders eschew capitalism, grow much of their own food, and live without electricity. They’ve dedicated their lives to protest, living off the land as
simply as possible, and are preparing their community for ecological disaster and to host climate refugees.
</item 17>

<item 18>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce believes the National Football League’s coverage of his rumoured girlfriend Taylor Swift is a bit too much.

Following his game against the New York Jets on 1 October, the 33-year-old Kansas City Chiefs tight end opened up about the NFL broadcast on the most recent
episode of his podcast, New Heights with Jason and Travis Kelce.
</item 18>

<item 19>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
Preacher: Cassidy

Preacher, the comic book by Garth Ennis and Steve Dillon — and its subsequent TV adaptation from Sam Catlin, Evan Goldberg, and Seth Rogen — starts with the
basic assumption that God is real, and has walked out on the job. A lot of things are fair game at that point, namely angels, demons, and the like, but it’s
still a shock when you meet Cassidy. A brawling, hard-drinking Irishman that’s already a load of fun when you meet him, Cassidy shoots up the power rankings
when he sinks his teeth into a poor sap, because he’s a vampire.

Spider-Man: The Animated Series: Morbius

Hands down the ballsiest Spidey villain to adapt in a cartoon for children that censors wouldn’t even let use the words “sinister” or “kill,” Morbius — the
Living Vampire — frankly had no business being in a Saturday morning lineup.
</item 19>

<item 20>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 20>

<item 21>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
CLICK HERE TO GET THE FOX NEWS APP

So it's challenged me on that level.

But as it challenges me, it also allows me to go further in that relationship — and to deepen my prayer life.
</item 21>

<item 22>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
We do not have to believe, harbor or entertain negative first thoughts. We can be proactive by intentionally choosing our second thought."

It is no accident that the pastor's new book, his second, is called "The Power of the Second Thought."

It dives into the power of understanding that the first thoughts we have are not always the best — and that it's wise to take some time and get to the "second
thoughts," which can yield greater understanding.

STORYTELLER REVEALS HIS FAITH AT WORK: ‘I REFUSE TO TRY TO SCREW SOMEONE IN THE NAME OF BUSINESS’

Said Bradley to Fox News Digital in emailed comments this week, "How can we choose a positive attitude and approach during the day? Reject and replace!"
</item 22>

<item 23>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Many would say the writing is on the wall for Twitch, after endless headlines about losing top talent, poor management, bad platform policies, and creator
burnout. But the idea that Twitch has lost its way after an ostensible golden era is an easy narrative that misses something much starker. If Twitch is in
trouble in 2023, it’s not because things have gotten worse. Everything you’re seeing is the natural progression of an unsustainable system. The prognosis has
always been terminal; we’ve just refused to see it because it’s been profitable.

It didn’t take long for publishers to see that Twitch could make or break a game. Around 2018, Twitch and its personalities turned Fortnite into a juggernaut so
powerful, much of the gaming industry started molding itself in its image. While an approachable aesthetic and surprising gameplay made for good viewing, what
kept Fortnite from being a mere fad was the model. Before, content expansions and adjustments could take months, if not years, to hit, and you might have to
shell out money to see any of it.
</item 23>

<item 24>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Ouija boards and other attempts to converse with the dead are spiritually dangerous practices that should not be viewed as innocent fun, an exorcist priest told
Fox News Digital.

"We too often forget that there is much more to this world than meets the eye," Fr. Dan Reehil told Fox News Digital. "Angels, demons, spirits and souls do
exist and they can have an impact on our life."

Rehill is a priest of the Diocese of Nashville. In 2018, he received exorcism training at Ateneo Pontificio Regina Apostolorum in Rome, and was installed as the
exorcist of the Diocese of Nashville that same year.

DO ANGELS EXIST? OVER HALF OF AMERICANS SAY YES, STUDY FINDS: ‘COMFORT AND REASSURANCE’

An exorcist, said Reehil, "is a priest chosen and installed by a bishop to exercise the office of deliverance ministry.
</item 24>

<item 25>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
While the playing habits of a Twitch streamer don’t represent the average player by any means, content creators certainly shape public opinion about games.

“Negative sentiment is very profitable,” says the AAA game developer, who noted that social media platforms are built to highlight popular — and sometimes
caustic — content. This dynamic sets up an inherent tension between game developers and hardcore players like Twitch streamers, who are not the main audience of
most games but are often some of the most visible players.

“I don’t at all think that streamers are embodying some typical player behaviors, like ‘Brandon,’” the developer continues, posing a name for an imaginary
everyday consumer. “There’s definitely a model of consumers nowadays who probably parrot those sentiments. They did not arrive at those conclusions themselves.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium”

The misinformation will vary, but Twitch both shapes that discourse while also becoming the very metric that people use to make sense of a game’s situation.
</item 25>

<item 26>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
The motto traces its roots to the Old Testament, the foundational text of Western Civilization.

"In God have I put my trust; I will not be afraid what man can do unto me," states Psalm 56:11. A substantially similar phrase appears in the Quran.

However, trust in God became encoded in both America's foundational spirit and foundational documents.

"We are all equal before God. Religion does not make someone better than another person." — Pastor Bradley

"We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights, that among
these are Life, Liberty and the pursuit of Happiness," reads the first principal listed in the Declaration of Independence.

FAITH DILEMMA IN FOCUS: ‘IT’S SUNDAY AND I HAVEN'T GONE TO CHURCH — WHAT DO I DO?'
</item 26>

<item 27>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
"The victims were left with night terrors, suicidal ideation, despair — and one man was impaled with chicken bones in his leg that flew across the kitchen," he
said.

"Stay away from all forms of occult practices — and stay close to God."

"Once the deliverance prayers were prayed, and the participants renounced all participation with the demons, the demonic activity ceased," he also said.

"Whenever we seek to engage demons, we move away from the One True God," said Reehil.

CLICK HERE TO GET THE FOX NEWS APP

Added the priest, "Stay away from all forms of occult practices — and stay close to God."

For more Lifestyle articles, visit www.foxnews.com/lifestyle.
</item 27>

<item 28>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
There's something there for everybody, which is what makes the app so universally appealing.

‘Simple act of surrender’

Question: You've described an experience earlier in your life in which you prayed about leaving all of your anxieties and worries aside, and instead trusted
that God would take care of things — and then after that came the role of Jesus in "The Chosen" for you. Is there a larger message here for people, things that
others might learn from your experience?

Roumie: I think it all comes down to the simple act of surrender to God in a person's life. And I went through this in a very visceral, substantial and
transformative way in my life five years ago.

I literally was on my knees and I said, "Jesus, I surrender myself to you. Take care of everything." And He did.
</item 28>

<item 29>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
"America needs to come to her senses and realize the goodness of God."

There are numerous signs that individual welfare and social cohesion suffer as God becomes a part-time or non-existent guide in our lives and our nation.

"We can't compartmentalize God into one day, hour or place," said Pastor Bradley. "This relationship with our Maker is 24-7, as God is the source of our
strength, love, security and hope."

MICHIGAN SIBLINGS REUNITE WITH THEIR 3-YEAR-OLD BROTHER AFTER HIS 6-MONTH HOSPITAL STAY FOR CANCER TREATMENT

"In God We Trust" is not a uniquely Judeo-Christian American concept. Some form of it has been expressed by other cultures, nations and faiths throughout
history.

The motto traces its roots to the Old Testament, the foundational text of Western Civilization.
</item 29>

<item 30>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
But God hasn't forsaken us. He's not abandoned us. He's faithful to us to the very end. And it's a matter of tapping into that faith and allowing Him to be more
involved in our lives — and surrendering is the first step to getting there.

And then, to continue to cultivate that relationship through prayer — that's how we sustain that surrender.

The Hallow app and especially this Advent challenge is a beautiful way to kickstart that, especially if a person hasn't ever tried praying consistently before.

‘So many options’

Question: For those who haven't used it yet, can you describe how the app is not a replacement for Scripture but actually offers robust access to the Bible?

Roumie: I narrate most of the New Testament in the app, so you have access to the Bible here, through many works and passages of Scripture and through [other
people] as well.

And if you want something that's very specific, it is here.
</item 30>

<item 31>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
Faith in God in the United States was not just a statement of religious faith, but a declaration of national identity and human equality.

God, the Creator in this case, was non-denominational — which itself became essential the principal of religious freedom in the United States.

"The motto doesn't nullify the freedom to choose faith. Nothing is forced," said the pastor.

NEW YORK VETERAN, 105, SHARES HER SECRET TO A FULFILLGN LIFE: FAITH, FAMILY AND ‘NO REGRETS’

"We are all equal before God. Religion does not make someone better than another person."

The Founding Fathers paved the way for a society that enjoyed both faith in a Creator and religious freedom.

Trust in God, as the source of individual liberty and a defense against abuses of man, were bedrock beliefs among the Founding Fathers, regardless of individual
philosophies.
</item 31>

<item 32>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
A Harvard study shares that optimism reduces the risk of dying prematurely — from overcoming trauma, making the most of your opportunities to overall life
satisfaction, positivity makes a difference."

WASHINGTON PASTOR ACKNOWLEDGES THE PAIN OF PUTDOWNS AGAINST THE CHRISTIAN FAITH: ‘ASK GOD FOR COURAGE’

The pastor said he wrote his most recent book, "The Power of the Second Thought," to help people gain habits to strengthen their mental health.

Bradley graduated from Dartmouth College and was playing professional soccer when he became ill — something that took 10 years to fully recover from. He said
finding hope during that time was challenging but is how he changes his "hopeless first thoughts."

"I didn't have a roadmap for finding hope or the tools to handle the intensity of my loss and pain," he said.

FAITH DILEMMA IN FOCUS: ‘IT’S SUNDAY AND I HAVEN'T GONE TO CHURCH — WHAT DO I DO?'
</item 32>

<item 33>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
"What do you want to know? Ask your question with a friend using the planchette that comes with the board, but be patient and concentrate because the spirits
can't be rushed. Handle the Ouija board with respect and it won't disappoint you," said the website.

While the Ouija board is marketed as a toy or board game, Reehil, from his point of view, disagrees with this characterization.

Divination and other occult practices are condemned by the Bible numerous times, said Fr. Reehil.

"Ouija boards should not be viewed in the same way as a typical board game," he said. "Although it is advertised as a game, it is far from it," he added.
"Rather, it is a form of divination."

Divination and other occult practices are condemned by the Bible numerous times, Reehil noted.
</item 33>

<item 34>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
Take care of everything." And He did.

"It's a matter of tapping into [our] faith and allowing Him to be more involved in our lives — and surrendering is the first step to getting there"

And then three months later, I got called to do "The Chosen." It was a point that I think my life was building to when that happened — and I realized that
trying to micromanage God was not something that was working in my favor.

'HALLOW' PRAYER APP ACCOMPLISHED ITS GOAL DURING THE GOP DEBATE, COMPANY SAYS: 'PRAY WITH ME REAL QUICK'

And once I let him take the wheel, everything changed. The decisive moment was that simple prayer of surrender.

And I think that's really difficult for people, especially when we feel so out of control. When we turn on the news and see what's going on today, it feels like
we have no control in our own lives.

But God hasn't forsaken us.
</item 34>

<item 35>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
FIRST SUNDAY OF ADVENT IS A REMINDER TO ‘WATCH’ AND PREPARE FOR CHRIST'S SECOND COMING, SAYS FAITH LEADER

There are thousands of prayers on this app. And I'm instantly transported into a sacred space, no matter where I am.

No matter what, if you live in a major city or if you live in a place that's just really busy, you can pop on your headphones and connect to the app. You start
praying with a meditation and you're instantly just transported.

This is something that I've been so grateful for — and especially as we go into the hubbub and the busyness of the Christmas season, it's something that I'm
relying on daily, to be able to just cut through all that noise.

‘Transformative for people’

Question: Are people reaching out to you about your involvement with the app and asking you more about it?
</item 35>

<item 36>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
In a phone interview with Fox News Digital on Monday, Los Angeles-based actor Jonathan Roumie spoke of his Christian faith, his prayer life and his hope that
others may find peace and serenity during this Advent season of 2023 — because "any opportunity to connect to Jesus is a welcome one," he said.

Roumie, perhaps best known for his role as Jesus Christ in "The Chosen," has paired up with Hallow, the No. 1 prayer app in the world, for a special Advent
prayer challenge for this holy season of preparation for Christmas. The 25-day prayer challenge began Monday — and as part of the effort, both he and actor Liam
Neeson guide people through a variety of prayers, meditations, Bible readings and more.

This is no mere gig, however, for Roumie.

He is a committed Christian and Catholic, with his own personal story of growing closer to God and continuing to do so each day.
</item 36>

<item 37>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
"Closeness with God is reflected and expressed in our relationships, the laws of the land, and morality. Real trust is essential in a vibrant relationship with
the living God, not merely lip service."

Survey after survey, however, along with countless anecdotal examples, paint an unmistakable picture of an America growing less religious and more secular.

The United States, it appears, no longer trusts God.

Many Americans and faith leaders believe the corresponding social decay, breakdowns of family, education, national heritage and basic science are the inevitable
outfall of a society that’s lost its guiding light.

"Closeness with God is reflected and expressed in our relationships, the laws of the land, and morality." - Pastor Bradley

Trust in God in recent decades appears to have been replaced by false idols of celebrity, technology and government.

"We have forsaken living water and created idols that can’t even hold water," said Pastor Bradley.

"America needs to come to her senses and realize the goodness of God."
</item 37>

<item 38>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
HALLOW APP ANNOUNCES COLLABORATION WITH LIAM NEESON FOR NEW ADVENT SERIES THIS YEAR

People can "disconnect from the chaos of the real world, the divisiveness, the anxiety" that exists, said Roumie, by connecting with Jesus through prayer.

They can find "peace and a deeper relationship with Christ, and I think that's really the goal of the prayer challenge," he said.

Roumie said that building a habit of prayer "is easier than people think."

He added, "As you consistently tap into that habit, you find your relationship with Jesus growing deeper and deeper, just automatically. And as a result, you
then experience much more peace, tranquility and serenity in your life and the ability to really muscle through some of the most difficult obstacles and
challenges that life can throw at you," he said.
</item 38>

<item 39>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
Trust in God has been a foundational principle of the United States since the days of colonial settlement.

The phrase "In God We Trust" has been an official statement of national faith since the Civil War and the official motto of the United States since 1956.

It remains just as essential today as the United States faces cultural upheaval with numerous signs that faith is waning, Pastor Jesse Bradley of Grace
Community Church in Auburn, Washington, near Seattle, told Fox News Digital this week.

WASHINGTON PASTOR ACKNOWLEDGES THE PAIN OF PUTDOWNS AGAINST THE CHRISTIAN FAITH: ‘ASK GOD FOR COURAGE’

"Abiding with God goes beyond and is more valuable than money, technology and entertainment," said Pastor Bradley, in a series of thoughtful comments when asked
to tackle the state of America’s relationship with God.

"The soul of a nation is the core, the essence and the deepest part of a country," he said.
</item 39>

<item 40>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“I think everybody is just, like, overwhelmed,” the Chiefs tight end replied.

“Take away your feelings for Taylor,” Jason added. “What is your honest opinion on how the NFL is treating celebrities at the games?”

Seemingly beating around the bush, Kelce remarked: “I think it brings a little more to the atmosphere, it brings a little bit more to what you’re watching. But
at the same time, I think...”

Before his younger brother could continue his thought, the Philadelphia Eagles player chimed in: “They’re overdoing it.”

“They’re overdoing it a little bit, for sure,” Kelce agreed. “Especially my situation. I think they’re just trying to have fun with it.”

While sports lovers may not be too pleased with the NFL’s focus on Swift, the football league’s supposed obsession with ongoing Swift and Kelce dating rumours
has paid off in terms of ratings.
</item 40>

<item 41>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 41>

<item 42>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
These three levels are temptation, obsession (which is also called "oppression") and possession.

'HALLOW' PRAYER APP ACCOMPLISHED ITS GOAL DURING THE GOP DEBATE, COMPANY SAYS: 'PRAY WITH ME REAL QUICK'

Temptation, said Reehil, is something experienced by everyone.

Obsession is "when demons torment people physically, spiritually, mentally or emotionally, or some combination of these."

Possession, which is arguably the most well-known of the three levels, is when a demon or demons "take physical possession of a person's body and make use of
its faculties," said Reehil.

"Possession is usually intermittent, almost never an uninterrupted possessing of the person’s body," he added.

Attempting occult practices, such as purportedly trying to contact the dead via an Ouija board, are a way to open oneself up to demonic activity inadvertently,
said Reehil.
</item 42>

<item 43>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
Some reports indicate that the phrase "In God We Trust" was used by Pennsylvania troops in the American Revolution and again by the state’s soldiers in the
Civil War.

"Then conquer we must/when our cause is just/and this be our motto/in God is our trust," Francis Scott Key wrote in the now largely unknown final stanza of the
poem that became the National Anthem.

"I believe we are at a crossroads spiritually." — Pastor Bradley of Washington

The phrase first appeared on coins from the U.S. Mint in 1865 at the end of the Civil War.

"In God We Trust" was added to paper currency in 1957, after it was made the official national motto.

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

"In God We Trust" on currency has been deemed constitutional in numerous rulings by the Supreme Court and lower courts.

The U.S.
</item 43>

<item 44>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 44>

<item 45>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Jets would have taken possession with barely more than a minute remaining, no timeouts and Zach Wilson behind center facing a ferocious Eagles pass rush.
Was having Hurts pass in a situation when gaining a first down is unlikely the smart play under the circumstances?

“Are coaches not willing to go against the slight statistical benefit that WPA (win probability added) provides?” the exec asked. “Is it no longer OK to let
your defense win the game when it clearly has a huge talent/performance advantage? This Eagles game was 14-12, not 37-35.”

Critics attuned to the trend toward aggressiveness pounce when teams pass up chances to go for the kill. Coaches know team owners tend to be fans, not football
strategists. They know owners listen to these criticisms. That can provide an incentive to make the aggressive play, to go down swinging.

“Everybody thinks they are playing Brady, Manning or Rodgers in two-minute,” a veteran coach said.
</item 45>

<item 46>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
And if you want something that's very specific, it is here. Plus, there are resources for mental health.

There is music.

And for me as a musician, music is so transportive and nourishing for the spirit — to be able to listen to music that kind of gets you in the mindset for prayer
and worship.

There are just so many options that people have that it's kind of mind-bending.

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Question: How has playing the role of Jesus in "The Chosen" changed your life and changed you?

Roumie: It's allowed me to go deeper into my own relationship with Him.

It's caused me to examine what exactly is my relationship with Him — and how can I go further in that relationship, how can I get close to Him, how can I grow
deeper in communion with Him.

CLICK HERE TO GET THE FOX NEWS APP

So it's challenged me on that level.
</item 46>

<item 47>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
He said turning to Jesus for a deeper meaning and learning to not take his "first thoughts" for fact was crucial to his overall mental health.

"The Word of God is living and active, bringing strength, courage, wisdom, and protection," he said.

"God's thoughts and ways are higher than ours, but when we spend time, each day reading His Word and listening to the voice of the Good Shepherd, we are filled
with new thoughts that change the trajectory of our lives."

Bradley also shared his dos and don'ts of positive thinking.

He said it's not "denial and pretending that there are no challenges," he said.

"Positive thinking is not flattery and frivolous compliments."

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Rather, positive thinking is realistic, full of truth and love — and aligned with heaven and scripture.

"Positive thinking is not self-consumption, self-absorption or selfishness. Positive thinking is not creating unrealistic expectations for other people and
putting extra stress on them to be perfect."
</item 47>

<item 48>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 48>

<item 49>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Reject and replace!"

He gave this list of examples:

Replace "People just slack and gossip at my job" with "I will work with all my strength, even when no one is looking"

Replace "There's no hope for my future" with "I am thankful for today and will keep doing the next right thing"

Replace "My children are annoying" with "My children are a gift from God"

Replace "I'll never have good friendships" with "I will pursue and support the people that I respect the most"

Replace "No one really cares about me" with "God is with me and loves me every day"

Said Bradley, "Johns Hopkins reports that there are links between positive thinking and health. People with a positive outlook are less likely to have a heart
attack or cardiovascular event."

"I didn't have a roadmap for finding hope or the tools to handle the intensity of my loss and pain."

Also, "Research from the University of North Carolina points to positive people being more resilient and finding more solutions to problems.
</item 49>

<item 50>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Pastor Jesse Bradley of Auburn, Washington runs Grace Community Church.

He's ministered to many, many people struggling with a variety of faith dilemmas and issues in their lives.

In this month of October 2023, as Americans grapple with a variety of issues, he addressed the notion of positive thinking — and shared with Fox News Digital
what it would "look like to change your thinking and shift in a new direction."

WASHINGTON PASTOR, ONCE GRAVELY ILL, SHARES HOW ‘THE POWER OF THE SECOND THOUGHT’ TRANSFORMED HIS LIFE

Said Pastor Bradley, "Psychologists report that we have in between 6,000 and 60,000 thoughts a day, based on the person and situation. The National Science
Foundation shares that up to 80% of our first thoughts are not helpful, even destructive."

What happens is that "when life is difficult, we can become flooded with thoughts that are drenched in fear, worry, stress, selfishness, impurity, selfishness
and lies.
</item 50>
=== END ITEM id=76247df80da1a544 ===
