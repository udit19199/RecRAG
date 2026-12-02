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

=== ITEM id=53e34266f3c84f21 ===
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
</item 1>

<item 2>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 2>

<item 3>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Swamp Thing, a plant-elemental hero who (depending on which comics you’re reading) might or might not be a mutated version of scientist Alec Holland, dates back
to 1971, and was successfully rebooted by Watchmen author Alan Moore in 1984. He’s had several previous screen incarnations, including Wes Craven’s 1982 movie
Swamp Thing, a three-season USA Network Swamp Thing series starting in 1990, and a little-watched, quietly dropped one-season series in 2019. DC Studios says
this movie “will investigate the dark origins of Swamp Thing.”

Booster Gold

DC hasn’t said much about this TV series, which brings the comics’ fan-favorite comic-relief character to the screen for his own adventures. The company’s
logline for the show is just “Booster Gold uses basic technology from the future to pretend to be a superhero in present day” — which is pretty much Booster
Gold’s traditional comics depiction as well.
</item 3>

<item 4>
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
</item 4>

<item 5>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode. In fact, I’d say it’s not that clear at all if SBF is getting a kicking or
a coat of polish in this interview when you consider Lewis’s celebration of SBF’s self-proclaimed (yet not quite proven) idealism, and the “Bankman-Fried-shaped
hold in the world” that exists.

You could say that confused message is very apt for cryptocurrency, where the process by which it works is forever murky and often misrepresented, at least to
most people.

If SBF didn’t intentionally aim to cynically defraud a bunch of people, in the long run he became one of the many who disastrously failed to manage the risk
inherent in crypto speculation. That’s ultimately what happened with FTX, as financial discrepancies racked up between the exchange and its sister company
Alameda Research (a trader itself on the platform).
</item 5>

<item 6>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Per a Deadline report, NBC accumulated an average of 27m viewers, with a total of 29m tuning in during the second quarter.

“That’s gotta be an NFL record right there,” Jason told his younger brother, as he noted that about two million viewers were estimated to be female. “I think a
few of them might have been there for Deadpool and, uh, Taylor.”

In the YouTube comments under the New Heights video podcast, fellow fans shared their opinions on the NFL’s coverage. “I agree the NFL needs to calm down.
Pissing off football fans is not how you repay your boi [sic] for all he’s done for the sport,” one person wrote.

Another remarked: “Pity Taylor. All she ever wanted was to watch the football game. Now she’s being blamed and hated left and right.”

“The NFL needs to seriously tone it down and let Trav and Tay explore this beautiful thing they have going on in peace,” someone else said.
</item 6>

<item 7>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
The channels publishers will pursue are varied, but Twitch streamers command a percentage of it. In recent years, we’ve seen a shift toward personality-based
promotion, with more and more publishers eschewing traditional press at launch in favor of coverage they can control. Blevins, by himself, apparently commanded
a $1 million payday for streaming Apex Legends, a game that’s popularity can be attributed to its enormous Twitch-focused launch.

Who can actually compete in the environment all of these conditions have created? Giant publishers who make live-service games, mostly. All 10 of the
most-watched games on Twitch in 2022 were live-service games with regular updates. And the cost goes beyond money. As Fortnite took off, developers at Epic
Games said that they experienced months of crunch that required 70-to-100-hour weeks to produce that industry-shaping content despite the publisher’s deep
pockets. That’s the model that a lot of this hinges on, an egregious work week that often still requires the cheap benefits of outsourcing and contractors who
are routinely laid off.
</item 7>

<item 8>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
And they needed to make money. A lot of it.

“Ensure that the paper gains a foothold in ordinary society and turns profitable,” Li said.

Falun Gong — or Falun Dafa, as some followers call it — is a kind of personal development movement started by Li in China in 1992. It combines tenets of
Buddhism and Taoism, and followers practice with meditation and flowing breath and movement exercises, and by studying Li’s teachings.

To his followers, Li is a God-like figure who can levitate, walk through walls and see into the future. His ultra-conservative and controversial teachings
include a rejection of modern science, art and medicine, and a denunciation of homosexuality, feminism and general worldliness.

In 1999, after thousands of Li’s followers silently protested its repression in Beijing, China banned it altogether. Labeling it a cult, the Chinese government
confiscated Falun Gong books, blocked websites, closed teaching centers and arrested practitioners.
</item 8>

<item 9>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
But they also haven’t really beaten anyone. They were down 14 points to Carolina. Do you think they are coming back from 13 down against Philly? In my opinion,
no.”

Advertisement

• Dallas Cowboys: Is this team any better than previous Dallas teams that fell short?

What I think: It’s a tough time to evaluate the Cowboys fairly because they were so bad against San Francisco on a big stage in their most recent game. I just
don’t see where Dallas is better or going to get considerably better, especially on offense. And every time they enjoy success, they seem to enjoy it a little
too much. That is a reflection of their owner.

Exec comment: “Run defense and consistency on defense, and then offensively, what is their identity? They just are not very good. Their best games are when they
play great defense and get turnovers, but that is not going to happen enough, especially against the good teams.”

• Detroit Lions: Have they fixed their defense?
</item 9>

<item 10>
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
</item 10>

<item 11>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
Emanuel means "God with us." That means because of Christmas, a new, category-busting power has come into the world, one not available for the tens of thousands
of years of human existence before.

Grace and a love that surpasses all understanding is what became available because of Christmas.

The story of Longfellow's famous poem is now the subject of a feature-length film, "I Heard the Bells," available on demand through most cable and streaming
platforms.

To an age of AI and computer technology, a little story about a 19th century poet may seem anachronistic.

Longfellow's poem still bears the truth because it was based on divine reality.

But bestselling author and nationally syndicated columnist Cal Thomas notes that from his standpoint, things never really change.

Said Thomas, "You can change hairstyles, clothes, styles, modes of transportation. You can even change politicians. But nothing really seems to change … A lot
of that has to do with human nature."
</item 11>

<item 12>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
CLICK HERE TO GET THE FOX NEWS APP

So it's challenged me on that level.

But as it challenges me, it also allows me to go further in that relationship — and to deepen my prayer life.
</item 12>

<item 13>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
(Unlike most major newspapers, The Epoch Times isn't audited by the two major independent collectors of circulation data.) The nonprofit has amassed a fortune,
growing its revenue by a staggering 685% in two years, to $122 million in 2021, according to the group’s most recent tax records.

Its editorial vision — fueled by a right-wing slant and conspiracy theories — is on display in recent reports on how “Jan. 6 Capitol Hill Security Footage
Challenges Key Narratives” and “Meteorologists, Scientists Explain Why There Is ‘No Climate Emergency.’” Its video series include a documentary-style film
alleging widespread vaccine injury and death and an exposé of an alleged world government agenda to harm farmers, cull the population and force survivors to eat
bugs.

What The Epoch Times lacks in standards, it makes up for in style and form, mirroring the aesthetics of journalism — a feature that’s attracted subscribers and
big-name supporters.

Anti-vaccine activist and presidential candidate Robert F. Kennedy Jr.
</item 13>

<item 14>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 14>

<item 15>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
Roumie: I've had so many people say they've cultivated a relationship with Jesus through prayer because they heard me talk about the app, or because they
watched "The Chosen" and then they started seeing this pop up in other places.

WHAT IS AN ADVENT AND WHAT DO ITS CANDLES MEAN DURING THIS HOLY SEASON?

And they've gotten introduced to the app and to a more deeply cultivated prayer life — and in some cases it's been absolutely transformative for people.

Some people who've never been to church started going to church. Some people who haven't been to church for 20 years have come back to the church. People have
converted — and all because they've fallen in love with the richness, the depth and the tradition of the Catholic Church.

And obviously [the Hallow app] is authentically Catholic, but it is for all Christians — Christians of all denominations. There's something there for everybody,
which is what makes the app so universally appealing.
</item 15>

<item 16>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 16>

<item 17>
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
</item 17>

<item 18>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
With this setup, The Good Fight endeavored to tell the story of Trump-era America as it was written, and while it had its blind spots, it often did a better job
of it than most cable news networks, telling unflinching stories about race in America, right-wing internet trolls, and the outrage economy that drives culture
wars. But it was also one of the most inventive shows on television — any given episode could have animated musical segments explaining geopolitics, stories
about a secret court that Mandy Patinkin runs like a game show, or a cutaway gag ruminating on whether or not Jeffrey Epstein had his penis frozen for
preservation. In this, it was the Star Trek of legal dramas, always different, full of ideas, and gloriously messy. —Joshua Rivera

Also good: Star Trek: Strange New Worlds, the best of a stellar crop of new Star Trek shows.
</item 18>

<item 19>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
$28 billion. And just like that, their target will be met.

USA Today via Reuters NFL, American Football – Taylor Swift reacts while sitting next to Donna Kelce watching the Kansas City Chiefs vs Chicago Bears game
during the first half at GEHA Field at Arrowhead Stadium, Kansas City, Missouri, USA | Image Credits: Denny Medley-USA TODAY Sports/Reuters

And while analysts like Stephen A. Smith may go around telling people they should be embarrassed of themselves for getting so invested in someone else’s
relationship, it is good business for the NFL. TMZ reported that #87’s jersey sales skyrocketed 400% and his Instagram followers by 276%. Yahoo Finance reported
a 53% rise in viewership among teen girls. Who would have thought in their wildest dreams that the NFL would manage to rope in this part of the population? The
October 1 matchup between the Chiefs and the Jets drew 27 million viewers.
</item 19>

<item 20>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
"Demons lie and impersonate dead people," said Reehil. "When asking a board for information about a deceased person, or a life decision, they are all too happy
to embed themselves into your life. Using an Ouija board is inviting a demon into your life, whether the person has that intention or not."

The Ouija board was first developed in the late 19th century as a parlor game; these were formerly called "talking boards."

At the time, séances and other spiritual practices were quite popular activities.

AS CATHOLIC CHURCH FACES PRECARIOUS CULTURAL TIME, BISHOP ROBERT BARRON OF MINNESOTA MODELS THOUGHTFUL FAITH

The board consists of an alphabet, the words "yes," "no," "goodbye," and the numbers zero through nine.
</item 20>

<item 21>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 21>

<item 22>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Exorcism is a specific form of prayer that the [Catholic] Church uses against the power of the devil."

The Catholic Church distinguishes between two forms of exorcisms, said Reehil. Exorcisms are either "major" or "minor."

"A major exorcism is performed only for one, who is demonstrably possessed by a demon or demons, and may only be performed by a priest the bishop has
specifically permitted to do so," said Reehil.

Conversely, a minor exorcism is associated with sacraments and blessings, said Reehil.

"Demonologists distinguish three levels of demonic incursion," explained Reehil. These three levels are temptation, obsession (which is also called
"oppression") and possession.
</item 22>

<item 23>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Ouija boards and other attempts to converse with the dead are spiritually dangerous practices that should not be viewed as innocent fun, an exorcist priest told
Fox News Digital.

"We too often forget that there is much more to this world than meets the eye," Fr. Dan Reehil told Fox News Digital. "Angels, demons, spirits and souls do
exist and they can have an impact on our life."

Rehill is a priest of the Diocese of Nashville. In 2018, he received exorcism training at Ateneo Pontificio Regina Apostolorum in Rome, and was installed as the
exorcist of the Diocese of Nashville that same year.

DO ANGELS EXIST? OVER HALF OF AMERICANS SAY YES, STUDY FINDS: ‘COMFORT AND REASSURANCE’

An exorcist, said Reehil, "is a priest chosen and installed by a bishop to exercise the office of deliverance ministry.
</item 23>

<item 24>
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
</item 24>

<item 25>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 25>

<item 26>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 26>

<item 27>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Steinhauser said that a series of interviews and introductions with politicians and media figures at that year’s Conservative Political Action Conference
offered access to a wider conservative audience. The Epoch Times was a “supporting sponsor” for this year’s conference.

“They take advantage of every opportunity,” Steinhauser, who is not currently working for The Epoch Times, continued. “They studied digital marketing. They
learned how to work the system. And they did it. They're smarter than people give them credit for, and they’ve got the money to back it up.”

As a nonprofit, The Epoch Times is exempt from most federal taxes. Its mission, according to tax filings, is independent journalism, “outside of political
interests and the pursuit of profit, for the public benefit and to be truly responsible to society.”

Neither the chairman nor the editor-in-chief of The Epoch Times returned multiple requests for comment. Representatives for The Epoch Times have previously
defended it against critical reporting, labeling reports of the paper’s conservative mission, and its penchant for misinformation, “smears.”
</item 27>

<item 28>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
It wasn’t wrong, he said, to favorably cover a politician who shared Falun Gong’s conservative values and whose goals aligned with their own.

“If someone comes along now who can help to halt the downward spiral that the world is in, then he is truly someone extraordinary!” Li said. “He would in effect
be helping us! Wouldn’t he be helping us to save people?”

The Epoch Times also employed a tactic more often associated with fake news content farms and scammers than news organizations, creating a network of inspiring
and cute-content pages and fake accounts to inflate The Epoch Times' reach.

In 2019, following reporting by NBC News, Facebook found that The Epoch Times had “leveraged foreign actors posing as Americans to push political content” and
banned it from future advertising, citing a violation of policies, including trying to circumvent review systems.
</item 28>

<item 29>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
The motto traces its roots to the Old Testament, the foundational text of Western Civilization.

"In God have I put my trust; I will not be afraid what man can do unto me," states Psalm 56:11. A substantially similar phrase appears in the Quran.

However, trust in God became encoded in both America's foundational spirit and foundational documents.

"We are all equal before God. Religion does not make someone better than another person." — Pastor Bradley

"We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights, that among
these are Life, Liberty and the pursuit of Happiness," reads the first principal listed in the Declaration of Independence.

FAITH DILEMMA IN FOCUS: ‘IT’S SUNDAY AND I HAVEN'T GONE TO CHURCH — WHAT DO I DO?'
</item 29>

<item 30>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
It was all live-service games like League of Legends and Fortnite.

In 2011, when Twitch first launched, content creation wasn’t fully a career and people still uploaded their photos to Facebook. Normal, everyday teens weren’t
yet decrying the hungry maw of the internet, and the generational shift toward work-life balance hadn’t yet taken hold. Twitch happened at the exact right time,
benefiting from a cadre of optimistic young users who grew up on the internet, happy to give away as much of themselves as they could. They didn’t even realize
it was happening, in many cases, and they couldn’t imagine the unsustainable system it would go on to create. People were just having fun.

Things have changed since then. Twitch has crowned millionaires, like Félix “xQc” Lengyel, who wear thick diamond chains around their necks while streaming. At
the same time, viewership is dropping after years of platform growth that was partially bolstered by the COVID-19 pandemic, all while top creators are streaming
less.
</item 30>

<item 31>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
FIRST SUNDAY OF ADVENT IS A REMINDER TO ‘WATCH’ AND PREPARE FOR CHRIST'S SECOND COMING, SAYS FAITH LEADER

There are thousands of prayers on this app. And I'm instantly transported into a sacred space, no matter where I am.

No matter what, if you live in a major city or if you live in a place that's just really busy, you can pop on your headphones and connect to the app. You start
praying with a meditation and you're instantly just transported.

This is something that I've been so grateful for — and especially as we go into the hubbub and the busyness of the Christmas season, it's something that I'm
relying on daily, to be able to just cut through all that noise.

‘Transformative for people’

Question: Are people reaching out to you about your involvement with the app and asking you more about it?
</item 31>

<item 32>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
But we’ve given them names and voices. And now we’ll see! Now we’ll see how glib they are!

Reich: David Attenborough couldn’t do this!

Sam, that reminds me of something you said to NPR earlier this year, about how you found success with Dropout in, instead of going broad for the viral video,
going for “something that feels special to a small group of people.” Has five years of Dropout inspired any advice for creators, or producers, or fans —
basically anyone who’s looking to get away from algorithmically powered viral demand, to other platform structures?

Reich: My advice is find a better business model. I think we live in an era of online content right now that is being defined and shaped by algorithms. And
that’s true no matter the platform. I think different platforms are shaping content in different ways, and that’s kind of exciting as a creator. Like, Which of
these sports am I most excited to play?
</item 32>

<item 33>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Travis Kelce believes the National Football League’s coverage of his rumoured girlfriend Taylor Swift is a bit too much.

Following his game against the New York Jets on 1 October, the 33-year-old Kansas City Chiefs tight end opened up about the NFL broadcast on the most recent
episode of his podcast, New Heights with Jason and Travis Kelce.
</item 33>

<item 34>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
That’s the headspace that I operate from. But to address the hurdles that you were talking about in terms of what lessons can be drawn, or what do we think
would have happened had those obstacles not been there? If those obstacles had not been there, well, my god, I would love for those obstacles not to have been
there, I would definitely press that button. Mostly to have prevented COVID, which would be a great boon to the world and global civilization—

Reich: See, I feel like you nailed it, Brennan. The big one I was going to point to is that this is relentless. Not in a bad way — like, we spent our lives as
entertainers starving, and then at some point, we arrive at the all-you-can-eat buffet — that’s like when we’ve really made it — and we go, My god, I’m gonna
have to eat so much, forever.
</item 34>

<item 35>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Things haven’t changed much since 2019 at some major studios: Diablo 4’s developers say they also underwent crunch to ship the game. Naturally, the action
role-playing game had Twitch integration from the jump, and alongside a detailed content roadmap. There’s little incentive for any of this to change, even as
big-budget games buckle under their own weight and studios are closing left and right. Not when publishers know that the longer a player is hooked, the more
likely it is that they’ll spend money.

At this point, live-service games need content creators like Twitch streamers to stay solvent. According to the developer speaking to Polygon, streamers help
old games transform into new and visible moments. Developers need live-service games to stay in the conversation, because the base experience can worsen without
a persistent player base.

It’s “not even from a cost perspective,” the developer says, though obviously more players make profits more viable. “But [if] we don’t have 20,000 players,
then matchmaking times are terrible.
</item 35>

<item 36>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
He said, “NASCAR is in a tough situation because they had to deliver more money as well and clearly if they went this route, that’s a good indication that’s
because they had to go this route to deliver more money for the industry.”

While NASCAR secured an impressive deal, there could be downsides to it and Stern explained it beautifully.

Adam Stern points out a key potential drawback with NASCAR’s new media rights deal

Safe to say, NASCAR has been struggling to keep their teams happy in terms of profitability. Since the introduction of the Next Gen cars, it has only become
more difficult for the Cup Series teams and teams in other competitions. While they have taken a commercial hit, they have piled up pressure on NASCAR to help
out in this case.

ADVERTISEMENT Article continues below this ad

In addition to that, Sports Business Journalist Adam Stern detailed one important issue with the new media rights deal. Speaking on the same podcast, he said,
“When you look at the deal with Warner Bros.
</item 36>

<item 37>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“I think everybody is just, like, overwhelmed,” the Chiefs tight end replied.

“Take away your feelings for Taylor,” Jason added. “What is your honest opinion on how the NFL is treating celebrities at the games?”

Seemingly beating around the bush, Kelce remarked: “I think it brings a little more to the atmosphere, it brings a little bit more to what you’re watching. But
at the same time, I think...”

Before his younger brother could continue his thought, the Philadelphia Eagles player chimed in: “They’re overdoing it.”

“They’re overdoing it a little bit, for sure,” Kelce agreed. “Especially my situation. I think they’re just trying to have fun with it.”

While sports lovers may not be too pleased with the NFL’s focus on Swift, the football league’s supposed obsession with ongoing Swift and Kelce dating rumours
has paid off in terms of ratings.
</item 37>

<item 38>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
He could discuss why he has always thought he might be an alien. “I truly feel like I’m not from this planet, always being the odd one out, having different
perspectives, thinking differently,” says Poyer, who is fascinated by stars.

Poyer has what philosophers call epistemic humility — he believes knowledge is limited and filtered by personal experiences. And now he is beginning to solve
the mysteries of his existence.

Advertisement

“My life has been changed forever,” he says. “And my purpose is to be a bright light for everybody that I touch and connect with.”

In March, Poyer will return to Resonance for another retreat. Also planning to go are his cousin who went with him last year, and some first-timers — his
mother, brother, a couple of friends and possibly a couple of teammates. He will be working on a documentary about ayahuasca.

A handpan is a steel musical instrument that generates sound through vibrations. Sound healers and meditators often play the handpan.
</item 38>

<item 39>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
This is an established principle — those origin stories aren’t all sunshine and rainbows! — but it’s doubly true in the universe of The Boys, where Gen V takes
place. This is a world where your powers manifest with your first period and then kill your mom, as happened to Marie (Jaz Sinclair). She eventually winds up at
Godolkin University, the only university for supes in particular, and — well, it’s the land of Vought International and The Boys. Trouble ensues from there.

What makes Gen V so compelling is how deftly it weaves together its themes. The (latest) conspiracy smoothly brings Marie and her cohort together, leapfrogging
tropes and letting the story flow. Gen V manages to do the impossible: Make superhero TV feel like more than a collection of origin story tropes, and let its
characters feel very grounded and like people.
</item 39>

<item 40>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Divination and other occult practices are condemned by the Bible numerous times, Reehil noted.

"The very action of using [the Ouija board] has profound spiritual consequences [that are] beyond our control," he said.

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Perhaps the most famous instance of purported demonic possession connected to Ouija board usage was the case of "Roland Doe," a young teenage boy from Maryland,
who underwent numerous major exorcisms in 1949, said Reehil.

Doe's story was adapted into the 1971 book "The Exorcist" by William Peter Blatty, which was then made into the 1973 movie starring Ellen Burstyn and Linda
Blair.

Reehil told Fox News Digital that he has personally seen six cases of demonic oppression that stemmed from Ouija board usage.
</item 40>

<item 41>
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
</item 41>

<item 42>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Bauer, an assistant journalism professor at the University of Alabama who studies conservative media. “An entire new kind of ecosystem of Covid deniers and
skeptics overlapped with right-wing media and were citing and drawing heavily upon The Epoch Times.”

The Epoch Times’ subscription page began hosting glowing testimonials from Steve Bannon, Glenn Beck and the far-right Arizona congressman Paul Gosar. The
organization became a reliable source for misinformation around Covid, its treatments and the vaccines.

The Epoch Times was also an early and aggressive promoter of election misinformation, according to the Election Integrity Partnership, a coalition of
researchers that documented misinformation and the 2020 vote. The group cited the news organization as a “repeat spreader” of false and misleading voter fraud
stories as well as a major promoter of debunked conspiracy theories around Dominion voting machines and the “Stop the Steal” movement, aimed at overturning the
election results. Months after the election, The Epoch Times refused to acknowledge the results.

With the new bedfellows came a new revenue stream.
</item 42>

<item 43>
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
</item 43>

<item 44>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
HALLOW APP ANNOUNCES COLLABORATION WITH LIAM NEESON FOR NEW ADVENT SERIES THIS YEAR

People can "disconnect from the chaos of the real world, the divisiveness, the anxiety" that exists, said Roumie, by connecting with Jesus through prayer.

They can find "peace and a deeper relationship with Christ, and I think that's really the goal of the prayer challenge," he said.

Roumie said that building a habit of prayer "is easier than people think."

He added, "As you consistently tap into that habit, you find your relationship with Jesus growing deeper and deeper, just automatically. And as a result, you
then experience much more peace, tranquility and serenity in your life and the ability to really muscle through some of the most difficult obstacles and
challenges that life can throw at you," he said.
</item 44>

<item 45>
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
</item 45>

<item 46>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
Mulligan: Yeah.

Reich: So, thank god for that bit of (it turns out) foresight, happy accident — which is we get to strut our stuff in lots of different ways despite the fact
that we’re beholden to these shows, which, so long as Dropout continues to be successful, will never be canceled? Because...?

Mulligan: Yeah, “no gods no masters” is a pretty exciting place to have found that [success]. And to Sam’s point too, yeah, every time that I go, Woof, we make
a lot of this show, I turn around and see the ghost of my absolutely starving 25-year-old self being like, [sarcastically] Oh, you got big problems, huh? Ohhh,
big guy got big problems! Wow! [villainously] I’ll kill you. And then I go, Ah, yes, back to it.

Reich: Yeah, I watch myself performing at the New York Renaissance faire.
</item 46>

<item 47>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
In conversation with his brother Jason, 35, the two addressed concerns from longtime football enthusiasts who were frustrated by the constant Swift references
throughout Sunday’s game at MetLife Stadium.

Not only did the football league promote last Sunday’s game by speculating whether the Grammy winner will attend the Chiefs-Jets match, but cameras were
constantly panning to the star-studded suite. During the game, Swift was joined an A-list group of guests, including her best friends Blake Lively and Ryan
Reynolds, Game of Thrones star Sophie Turner, and actor Hugh Jackman.

The NFL also introduced a special segment with Carson Daly and The Voice, where the famed host attempted to explain the specifics of football to “Swifties.”

In the New Heights podcase episode, titled “The NFL Needs to Calm Down”, Jason asked his brother plainly whether he thought the football was “overdoing it” with
the coverage of Swift during the game.

“I think everybody is just, like, overwhelmed,” the Chiefs tight end replied.
</item 47>

<item 48>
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
</item 48>

<item 49>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
We do not have to believe, harbor or entertain negative first thoughts. We can be proactive by intentionally choosing our second thought."

It is no accident that the pastor's new book, his second, is called "The Power of the Second Thought."

It dives into the power of understanding that the first thoughts we have are not always the best — and that it's wise to take some time and get to the "second
thoughts," which can yield greater understanding.

STORYTELLER REVEALS HIS FAITH AT WORK: ‘I REFUSE TO TRY TO SCREW SOMEONE IN THE NAME OF BUSINESS’

Said Bradley to Fox News Digital in emailed comments this week, "How can we choose a positive attitude and approach during the day? Reject and replace!"
</item 49>

<item 50>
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
</item 50>

<item 51>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
This team is relatively young. They are scrappy. The fact that they have been there before gives them a chance. I think the quarterback is growing.”

• Cincinnati Bengals: Can Joe Burrow hold up for a full season?

What I think: Burrow is looking healthier over the past two weeks. The bye week comes at a great time for Burrow to get even healthier, but check out the
schedule on the other side: San Francisco, Buffalo, Houston, Baltimore, Pittsburgh and Jacksonville. Cincy still has a second game with the Steelers, plus games
against Kansas City and Cleveland. I’m worried Burrow will wear down against these defenses.

Exec comment: “You cannot always expect Joe Burrow to create magic with a bottom-half offensive line. The line is my concern all the way.”

Advertisement

2. Are teams sometimes going too far playing to win? The Eagles come to mind after falling 20-14 to the Jets.
</item 51>

<item 52>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Bradley said, "Positive thinking is relational, and there is no greater source of joy in our lives than God."
</item 52>

<item 53>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
The U.S. Congress voted to reaffirm "In God We Trust" as the national motto by a bote of 396-6 in 2011.

But faith in God today clearly faces challenges — with society at large likely suffering.

"I believe we are at a crossroads spiritually," said Pastor Bradley.

"God knows us completely and loves us perfectly. It’s good to have trust written on our currency, but what really matters is that it is written on our hearts."

CLICK HERE TO GET THE FOX NEWS APP

"We have wandered away from God in countless ways, including idolatry, materialism, pride and hatred."

He added, "May God have mercy on us in spite of our rebellion."
</item 53>

<item 54>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Dead Boy Detectives

In spite of a series of cancellations and shake-ups at Max, Neil Gaiman confirmed in January 2023 that the streamer’s Sandman comics spinoff Dead Boy Detectives
was actively in production. But that February, the news broke that Max had sold the series to Netflix, because it doesn’t fit with James Gunn’s plans for Warner
Bros. DC content. The series is based on a pair of ghost boys, Charles Rowland and Edwin Paine, who were introduced in Sandman’s Season of Mists storyline and
later got their own 2001 comics miniseries. They also turned up in season 3 of Max’s Doom Patrol series.
</item 54>

<item 55>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
With the new bedfellows came a new revenue stream. Though Falun Gong practitioners had been a reliable source of small donations in previous years, in 2020 the
group started to receive gifts and grants from big money conservative donors.

While The Epoch Times is not required to list its donors, it reported $8.4 million in revenue from contributions and grants in 2020 and 2021. Tax documents from
that period filed by scores of donors, accessed through ProPublica’s nonprofit explorer, show some of those funds came from conservative donors and foundations.

In 2021, The Epoch Times received $55,750 from the National Christian Charitable Foundation, which connects anonymous donors with Christian causes, and $31,000
from Donors Trust, a fund for conservative and libertarian donors. Smaller donations came from individuals — real estate agents, investors and surgeons among
them — and small family foundations, most of which support right-wing causes, including evangelical Christian groups, anti-vaccine groups and far-right media
organizations.
</item 55>

<item 56>
What’s at stake in the Supreme Court’s landmark social media case (TechCrunch, 2023-10-04T20:07:42+00:00)
What does this have to do with the First Amendment?

The case revolves around First Amendment rights — but, counterintuitively, it’s the rights of social media companies that are in question, not the rights of
their users.

“The question here is: Do social media companies have a First Amendment protected right to exercise what you might call editorial judgment?”

“These cases are about the First Amendment and how the First Amendment applies to social media companies. And then more specifically, what the First Amendment
has to say about content moderation, which is obviously a subset, although a really big and important subset of what social media companies do,” Barrett said.

“The question here is: Do social media companies have a First Amendment protected right to exercise what you might call editorial judgment — or what you also
might call content moderation — in sorting out what expression does and does not appear on the platforms that they own? So it’s just not clear right now what
precisely the First Amendment says about that question.”

Are the Texas and Florida laws identical?
</item 56>

<item 57>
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
</item 57>

<item 58>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
"The victims were left with night terrors, suicidal ideation, despair — and one man was impaled with chicken bones in his leg that flew across the kitchen," he
said.

"Stay away from all forms of occult practices — and stay close to God."

"Once the deliverance prayers were prayed, and the participants renounced all participation with the demons, the demonic activity ceased," he also said.

"Whenever we seek to engage demons, we move away from the One True God," said Reehil.

CLICK HERE TO GET THE FOX NEWS APP

Added the priest, "Stay away from all forms of occult practices — and stay close to God."

For more Lifestyle articles, visit www.foxnews.com/lifestyle.
</item 58>

<item 59>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
I want to know who they’re with, where they’re going. Even now that they’re driving, I want them to text me when they arrive and when they’re heading home."

LIKE WHAT YOU’RE READING? CLICK HERE FOR MORE ENTERTAINMENT NEWS

Bure explained that they "work hard to keep our communication open and talk through any situation" and they are "always willing to listen."

"But I don’t always say yes," she added. "My goal as a parent is not to make my kids happy but to guide them to be respectful, curious, responsible, resilient,
kind, giving and thoughtful adults."

NATASHA BURE PRAISES MOM CANDACE CAMERON FOR HER FAITH, BEING 'BOLD' AMID BACKLASH

Kristen Bell and Dax Shepard

Kristen Bell and Dax Shepard share two daughters together, Lincoln, 10, and Delta, 8, and have been married for 10 years.
</item 59>

<item 60>
The new, ‘efficient’ Spotify has a very different approach to podcasting (The Verge, 2023-10-25T16:10:29+00:00)
It doesn’t mean that Spotify’s contributions to podcasting will be insignificant — as one audio industry professional said to me, the translation thing could be
a total game-changer for the medium (if it’s not a complete dud). But we should not expect those contributions to come in the form of original content.

The main question I am left with after these results is where Spotify’s licensing deals fit in. I wish during the call that someone had asked Ek about the plan
for big-name talent like Joe Rogan, Alex Cooper, and Dax Shepard as their deals come up for renewal. On one hand, they have the scale (Rogan especially). On the
other, they cost a chunk of cash (... Rogan especially). I will have more on this later this week, but it will be interesting to see how much Spotify and its
investors can stomach spending on the biggest names in podcasting.

Wondery puts its podcasts on TV

That’s certainly one way to get podcasts to the masses.
</item 60>

<item 61>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“I appreciate you always trying to make it to both of our games.”

“She also told me thank you because she was in an alternate universe, she was sitting there with Deadpooland Wolverine,” Kelce added, referencing Reynolds’ and
Jackman’s respective superhero movie characters. “It was a hot ticket, man, you know what I’m saying? That suite was rockin’.

“They were enjoying themselves. Somebody told me that everybody was enjoying themselves in that suite,” Kelce said.

Not only has NFL viewership increased since Swift began attending her rumoured boyfriend’s games, but jersey sales for the Chiefs tight end have reportedly
spiked by 400 per cent, according to a report from the NFL’s e-commerce partner, Fanatics.

Following critcism the league is focusing too much on Swift, the NFL responded with an official statement handed to People on 4 October.

“We frequently change our bios and profile imagery based on what’s happening in and around our games, as well as culturally,” the message read.
</item 61>

<item 62>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Or connections will be pretty bad because we can’t mobilize players together in a single match. There’s all these cascading effects.”

While a Twitch streamer’s livelihood depends on having a steady stream of content, the system taxes them, too. Tenney’s goodbye to his fans was a crushing one,
because the path that led him there was fueled by lost youth and a dream. Over time, the promise of a dream job — get paid to play games! — became corporatized,
and contracts turned things ugly. Tenney said he started feeling trapped, and he didn’t like how much his decisions started being motivated by money. Tenney is
hardly alone here now that Twitch has “grown up.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium,” the game developer, who also
spent years as a serious Twitch streamer, says. It’s been years, but he says he’s still recovering from the burnout of livestreaming all the time.
</item 62>

<item 63>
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
</item 63>

<item 64>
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
</item 64>

<item 65>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
While the playing habits of a Twitch streamer don’t represent the average player by any means, content creators certainly shape public opinion about games.

“Negative sentiment is very profitable,” says the AAA game developer, who noted that social media platforms are built to highlight popular — and sometimes
caustic — content. This dynamic sets up an inherent tension between game developers and hardcore players like Twitch streamers, who are not the main audience of
most games but are often some of the most visible players.

“I don’t at all think that streamers are embodying some typical player behaviors, like ‘Brandon,’” the developer continues, posing a name for an imaginary
everyday consumer. “There’s definitely a model of consumers nowadays who probably parrot those sentiments. They did not arrive at those conclusions themselves.”

“There is inherently [a] vicious and negative cycle for everyone involved, for how live service interacts with Twitch as a medium”

The misinformation will vary, but Twitch both shapes that discourse while also becoming the very metric that people use to make sense of a game’s situation.
</item 65>

<item 66>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
2016’s Silence is in conversation with, if not a synthesis of, the ideas explored in The Last Temptation of Christ and Kundun; all three are searching,
anti-commercial religious films Scorsese struggled for years to get made.

In all Scorsese’s late-period films (along with the passel of rock documentaries he’s made during this era, including his two on Bob Dylan and one on George
Harrison), Scorsese is consciously returning to certain pet subjects and periods in his work — not to repeat himself, but to revise and add greater perspective.
There’s a sense that he’s trying to adjust his positions with the clear eye of an older person who has seen more of the world, dropped his pretensions, and lost
his capacity for bullshit. His later films return to his old themes and obsessions, but in the process, they’ve become more contemplative.

New tricks

This era has included some radical departures for Scorsese as well.
</item 66>

<item 67>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
"What do you want to know? Ask your question with a friend using the planchette that comes with the board, but be patient and concentrate because the spirits
can't be rushed. Handle the Ouija board with respect and it won't disappoint you," said the website.

While the Ouija board is marketed as a toy or board game, Reehil, from his point of view, disagrees with this characterization.

Divination and other occult practices are condemned by the Bible numerous times, said Fr. Reehil.

"Ouija boards should not be viewed in the same way as a typical board game," he said. "Although it is advertised as a game, it is far from it," he added.
"Rather, it is a form of divination."

Divination and other occult practices are condemned by the Bible numerous times, Reehil noted.
</item 67>

<item 68>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Epoch Times representatives also deny an affiliation with Falun Gong, despite the two groups’ clear financial and organizational ties: The Epoch Times board
members and most staff are Falun Gong practitioners. The nonprofits behind The Epoch Times and Friends of Falun Gong, the movement’s advocacy organization,
share executives and provide grants and services to each other, according to tax filings. And the newspaper, along with a digital production company and the
heavily advertised dance troupe Shen Yun, make up a nonprofit network that the leader of the religious movement calls “our media.”

Li Hongzhi during an interview in New York in 1999. Henny Ray Abrams / AFP via Getty Images

In 2009, Li Hongzhi came to speak to his followers, volunteers who worked at The Epoch Times’ offices in Manhattan. Li’s instructions for the group were simple.
They needed to reach people outside of the Falun Gong religious community. And they needed to make money. A lot of it.
</item 68>

<item 69>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
Trust in God has been a foundational principle of the United States since the days of colonial settlement.

The phrase "In God We Trust" has been an official statement of national faith since the Civil War and the official motto of the United States since 1956.

It remains just as essential today as the United States faces cultural upheaval with numerous signs that faith is waning, Pastor Jesse Bradley of Grace
Community Church in Auburn, Washington, near Seattle, told Fox News Digital this week.

WASHINGTON PASTOR ACKNOWLEDGES THE PAIN OF PUTDOWNS AGAINST THE CHRISTIAN FAITH: ‘ASK GOD FOR COURAGE’

"Abiding with God goes beyond and is more valuable than money, technology and entertainment," said Pastor Bradley, in a series of thoughtful comments when asked
to tackle the state of America’s relationship with God.

"The soul of a nation is the core, the essence and the deepest part of a country," he said.
</item 69>

<item 70>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Many would say the writing is on the wall for Twitch, after endless headlines about losing top talent, poor management, bad platform policies, and creator
burnout. But the idea that Twitch has lost its way after an ostensible golden era is an easy narrative that misses something much starker. If Twitch is in
trouble in 2023, it’s not because things have gotten worse. Everything you’re seeing is the natural progression of an unsustainable system. The prognosis has
always been terminal; we’ve just refused to see it because it’s been profitable.

It didn’t take long for publishers to see that Twitch could make or break a game. Around 2018, Twitch and its personalities turned Fortnite into a juggernaut so
powerful, much of the gaming industry started molding itself in its image. While an approachable aesthetic and surprising gameplay made for good viewing, what
kept Fortnite from being a mere fad was the model. Before, content expansions and adjustments could take months, if not years, to hit, and you might have to
shell out money to see any of it.
</item 70>

<item 71>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
"America needs to come to her senses and realize the goodness of God."

There are numerous signs that individual welfare and social cohesion suffer as God becomes a part-time or non-existent guide in our lives and our nation.

"We can't compartmentalize God into one day, hour or place," said Pastor Bradley. "This relationship with our Maker is 24-7, as God is the source of our
strength, love, security and hope."

MICHIGAN SIBLINGS REUNITE WITH THEIR 3-YEAR-OLD BROTHER AFTER HIS 6-MONTH HOSPITAL STAY FOR CANCER TREATMENT

"In God We Trust" is not a uniquely Judeo-Christian American concept. Some form of it has been expressed by other cultures, nations and faiths throughout
history.

The motto traces its roots to the Old Testament, the foundational text of Western Civilization.
</item 71>

<item 72>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
While on his working vacation in Maine, Kalmus invited NBC News for a short visit to the community to see the crisis through the eyes of Americans taking it as
seriously as anyone.

The Possibility Alliance is an 11-acre homestead that operates without power, running water or a sewer system. The Hughes family, which operates the alliance,
pays only one monthly bill for landline phone service. (Evan Bush / NBC News)

Detoxifying

About a decade ago, Kalmus ditched a promising academic career in astrophysics to study the physics of climate change instead.

He made other changes too. He stopped flying, became a vegetarian and ditched gasoline-powered cars (he drives a Tesla), cutting his personal emissions by about
90%, according to his math.

It wasn’t a political statement, but a detoxification.

“Burning fossil fuels started to feel more and more disgusting,” he said.

Ethan Hughes, who operates the Possibility Alliance, rejects globalization and thinks capitalism is a ruinous symptom of “greed and separation.”
</item 72>

<item 73>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
There's something there for everybody, which is what makes the app so universally appealing.

‘Simple act of surrender’

Question: You've described an experience earlier in your life in which you prayed about leaving all of your anxieties and worries aside, and instead trusted
that God would take care of things — and then after that came the role of Jesus in "The Chosen" for you. Is there a larger message here for people, things that
others might learn from your experience?

Roumie: I think it all comes down to the simple act of surrender to God in a person's life. And I went through this in a very visceral, substantial and
transformative way in my life five years ago.

I literally was on my knees and I said, "Jesus, I surrender myself to you. Take care of everything." And He did.
</item 73>

<item 74>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 74>

<item 75>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
Preacher: Cassidy

Preacher, the comic book by Garth Ennis and Steve Dillon — and its subsequent TV adaptation from Sam Catlin, Evan Goldberg, and Seth Rogen — starts with the
basic assumption that God is real, and has walked out on the job. A lot of things are fair game at that point, namely angels, demons, and the like, but it’s
still a shock when you meet Cassidy. A brawling, hard-drinking Irishman that’s already a load of fun when you meet him, Cassidy shoots up the power rankings
when he sinks his teeth into a poor sap, because he’s a vampire.

Spider-Man: The Animated Series: Morbius

Hands down the ballsiest Spidey villain to adapt in a cartoon for children that censors wouldn’t even let use the words “sinister” or “kill,” Morbius — the
Living Vampire — frankly had no business being in a Saturday morning lineup.
</item 75>

<item 76>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Lanterns

The 2011 live-action Green Lantern movie (starring Ryan Reynolds as original Green Lantern Hal Jordan) was such a legendary flop it scuttled DC’s plans at the
time for a new interconnected superhero universe, and Reynolds keeps finding new ways to publicly mock the film, especially in his Deadpool movies. This
intergalactic-cop TV series will attempt to revive Hal Jordan for the screen, teaming him up with later Green Lantern John Stewart to “uncover a dark mystery.”

Paradise Lost

This series is set in Wonder Woman’s home island of Themyscira, and DC’s press release says it “focuses on the genesis and political intrigue of an island of
all women.” Sounds a bit like The Lord of the Rings: The Rings of Power, in terms of turning a familiar fantasy story into a political origin story. It’s
unclear as of yet whether Wonder Woman herself will have a role in the story, and whether the series will connect with Patty Jenkins’ Wonder Woman movies.
</item 76>

<item 77>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Anti-vaccine activist and presidential candidate Robert F. Kennedy Jr. calls The Epoch Times a daily read, among his most trusted news sources. “They have a
real bias against China, but on other reporting, they’re very courageous and it’s real journalism,” Kennedy said in an interview with NBC News this summer.

In July, Rep. Ralph Norman, R-S.C., recited the history of The Epoch Times into the congressional record. “This is all about one word: freedom,” Norman said.

The Epoch Times has yet to throw its weight behind a candidate for 2024, but heading into the election cycle, it is moving into new and bigger office spaces and
production studios in California, hiring mainstream news veterans who are not affiliated with Falun Gong, and revving up an ad-buying blitz.

“They achieved the goal,” said Brendan Steinhauser, a Texas-based Republican strategist hired by The Epoch Times in 2018 to open doors to conservative
politicians and players.
</item 77>

<item 78>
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
</item 78>

<item 79>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
Faith in God in the United States was not just a statement of religious faith, but a declaration of national identity and human equality.

God, the Creator in this case, was non-denominational — which itself became essential the principal of religious freedom in the United States.

"The motto doesn't nullify the freedom to choose faith. Nothing is forced," said the pastor.

NEW YORK VETERAN, 105, SHARES HER SECRET TO A FULFILLGN LIFE: FAITH, FAMILY AND ‘NO REGRETS’

"We are all equal before God. Religion does not make someone better than another person."

The Founding Fathers paved the way for a society that enjoyed both faith in a Creator and religious freedom.

Trust in God, as the source of individual liberty and a defense against abuses of man, were bedrock beliefs among the Founding Fathers, regardless of individual
philosophies.
</item 79>

<item 80>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Jets would have taken possession with barely more than a minute remaining, no timeouts and Zach Wilson behind center facing a ferocious Eagles pass rush.
Was having Hurts pass in a situation when gaining a first down is unlikely the smart play under the circumstances?

“Are coaches not willing to go against the slight statistical benefit that WPA (win probability added) provides?” the exec asked. “Is it no longer OK to let
your defense win the game when it clearly has a huge talent/performance advantage? This Eagles game was 14-12, not 37-35.”

Critics attuned to the trend toward aggressiveness pounce when teams pass up chances to go for the kill. Coaches know team owners tend to be fans, not football
strategists. They know owners listen to these criticisms. That can provide an incentive to make the aggressive play, to go down swinging.

“Everybody thinks they are playing Brady, Manning or Rodgers in two-minute,” a veteran coach said.
</item 80>

<item 81>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
MEET THE AMERICAN WHO PLANTED THE FIRST CHRISTMAS TREE FARM: NEW JERSEY ENTREPRENEUR W. V. MCGALLIARD

The words then repeat "Of peace on earth, good-will to men!" through the start of war and the blasts of bombs.

Then from each black, accursed mouth

The cannon thundered in the South,

And with the sound

The carols drowned

Of peace on earth, good-will to men!

It then questions God's existence and omnipotence.

And in despair I bowed my head;

"There is no peace on earth," I said;

"For hate is strong,

And mocks the song

Of peace on earth, good-will to men!"

Finally, through the din, it lets the bells speak of that one great truth.

Then pealed the bells more loud and deep:

"God is not dead, nor doth He sleep;

The Wrong shall fail,

The Right prevail,

With peace on earth, good-will to men."
</item 81>

<item 82>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
[laughs] Adam Conover, who is one of my dear, dear friends and also remains pretty mixed about digital versus traditional entertainment, he’s not sure where he
wants to fall in terms of those those relative opportunities. He’s like, The thing about digital is you create for yourself a jail, and then you have to live in
that jail forever, because your audience wants that from you, again and again and again. Whereas in traditional media, you have a certain amount of seasons, and
maybe you get canceled, then you move on to something else.

I think Brennan and I both are in jail right now. The way in which we’re lucky is we both jailed ourselves inside anthology series.

Mulligan: Yeah.
</item 82>

<item 83>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
— Ryan Selkis 🪳 (@twobitidiot) October 2, 2023

Shameful that Michael Lewis is defending SBF. “They had a great real business. If no one had cast aspersions on the business, if there hadn’t been a run on
customers deposits, they’d still be making tons of money” – Michael Lewis That's not true. They are not a bank, they're… pic.twitter.com/vRKBbgzITe — Dan Held
(@danheld) October 2, 2023

But even so, Noff is defensive: She also believes crypto is no worse than the stock market, which can also be manipulated and mishandled.

“Even when you identify corruption, I don’t think that means we don’t believe in the system in question,” she added.

Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode.
</item 83>

<item 84>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Marvel built its comic book revolution on the back of one idea: rendering colorful superheroes as relatable. In the mid 20th century, DC do-gooders were
essentially square-jawed Sunday school teachers, which let Marvel corner the market on heroes with human depth and fragility. The Fantastic Four were vulnerable
to insecurity and in-fighting. The X-Men represented the cost of bigotry on a wide scale.

But Spider-Man represented this new wave best. Consumed by youthful everyman angst and desperate to find balance in his life, Spider-Man is broadly sympathetic.
We identify with his struggles and his little glimmers of connection and triumph — which makes him the perfect superhero for Thanksgiving. And Spider-Man
writers know it.

Thanksgiving has a complicated history, tied to the roots of American colonialism, and more recently processed through a lens of joyful capitalism. But feeding
friends and family is perhaps one of the most humane acts we can pursue.
</item 84>

<item 85>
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
</item 85>

<item 86>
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
</item 86>

<item 87>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
This will be the first appearance of WildStorm canon in live-action film.

Supergirl: Woman of Tomorrow

Just as Superman: Legacy is meant to present a new view of Superman for the DCU, Woman of Tomorrow is being billed as “a science fiction adventure” that
“presents a Supergirl viewers are not used to seeing.” The movie will be based on Tom King’s celebrated Supergirl comics, and will presumably not touch on
anything from the six-year run of Supergirl on The CW starring ​​Melissa Benoist.

Swamp Thing

The recent appearance of Man-Thing in Marvel’s black-and-white special Werewolf by Night suggested there can be space for mainstream superhero comics’
occasional forays into EC Comics-style “weird horror” territory. But it’ll be a while before we get to see what that looks like on the DC side.
</item 87>

<item 88>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
A former employee of a regional Epoch Times operation who asked not to be identified because he feared retribution said that in order to send the papers to the
most likely customers, they bought lists of addresses from data brokers, specifically for conservatives aged 60 and over. And many of the new subscribers are
seniors, according to an employee’s account shared at a Falun Gong conference.

But hundreds of online complaints suggest that not all of the new customers are satisfied.

“I’ve had the terrible misfortune of being subscribed to the Epoch Times without my consent,” one reads. Another says: “I want to stop receiving Epoch Times
emails. That is all I want.”

The Epoch Times print newspaper in Augusta, Ga., in 2020. Elijah Nouvelage / Bloomberg via Getty Images file

As The Epoch Times’ marketing strategy shifted, so did the content — and by 2020, it became a megaphone for the U.S.’s most extreme right-wing stories.
</item 88>

<item 89>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
In practice, this hasn’t actually amounted to much more than bloated episode length and the occasional one-off experiment, like Arrested Development season 4 or
Netflix’s choose-your-own heist show Kaleidoscope.

The Good Fight, however, was different. The show opened its first season in 2017 with a very clear mission statement, as Diane Lockhart (Christine Baranski), a
character from series predecessor The Good Wife, prepares to leave her cushy job as partner at a law firm to become a fashionable expat in Italy after the
election of Donald Trump. Unfortunately for her, she loses her nest egg when her money is tied up in a Ponzi scheme, and is forced to go back to work — not at
her old, majority-white firm, but at Chicago’s largest Black law firm.
</item 89>

<item 90>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 90>

<item 91>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
In a phone interview with Fox News Digital on Monday, Los Angeles-based actor Jonathan Roumie spoke of his Christian faith, his prayer life and his hope that
others may find peace and serenity during this Advent season of 2023 — because "any opportunity to connect to Jesus is a welcome one," he said.

Roumie, perhaps best known for his role as Jesus Christ in "The Chosen," has paired up with Hallow, the No. 1 prayer app in the world, for a special Advent
prayer challenge for this holy season of preparation for Christmas. The 25-day prayer challenge began Monday — and as part of the effort, both he and actor Liam
Neeson guide people through a variety of prayers, meditations, Bible readings and more.

This is no mere gig, however, for Roumie.

He is a committed Christian and Catholic, with his own personal story of growing closer to God and continuing to do so each day.
</item 91>

<item 92>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 92>

<item 93>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
“I’m not playing the best that I’ve played in my career. There are probably two plays I really want back. But I’m doing a lot. And in a very deep sense, I
absolutely love that I’m entrusted with doing as much as I’m doing on this defense.”

Ayahuasca gifted him in another way — with perspective.

Ego is a powerful force in professional athletes. It helps them ascend and often hastens their downfalls. In previous seasons, Poyer believes his responses to
successes and failures were too ego-driven. Football was him — he has an NFL logo tattooed on his left shoulder — and he was football.

Advertisement

Not anymore.

“We still have games left that I’m excited about, but I knew some way, somehow, this universe was going to test me this year,” he says. “We lost DaQuan Jones,
Matt Milano and Tre’Davious White for the season. It’s hard. This s— is hard.
</item 93>

<item 94>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Is the new media rights deal a game-changer for NASCAR?

ADVERTISEMENT Article continues below this ad

Just a couple of days back, NASCAR finalized a $7.7 billion deal with Fox Sports, NBC, Amazon, and Warner Bros. Discovery. With such a lucrative deal securing
seven years of revenue, surely it seems like a lot of money. But is that really the case?

NASCAR secured almost a 40% increase over their current media rights deal yet there’s something that doesn’t fit perfectly. Sports Business Journal journalist
Adam Stern recently cleared a few things out when he attended the Dirty Mo Live podcast. With the Cup Series already facing a 5% drop in viewership this year,
Stern discussed how the new deal could impact the ratings.

At first, the renowned journalist explained how the sanctioning body would have loved to stay with Fox Sports and NBC. However, given that it would have most
likely resulted in less money, NASCAR opted to explore other options.
</item 94>

<item 95>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

How can there be "Joy To the World" when there is so much sorrow on Earth?

How can there be thoughts of sleigh bells jingling, chestnuts roasting on an open fire or Jack Frost nipping at our noses when war rages in Israel and Ukraine,
and deep hatred of God's chosen people continues seething in our nation's streets?

Henry Wadsworth Longfellow, one of America's greatest poets, thought the same exactly 160 years ago.
</item 95>

<item 96>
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
</item 96>

<item 97>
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
</item 97>

<item 98>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
This season, NFL’s Thanksgiving Day games created history. Across all the three games, the NFL recorded an average viewership of 34.1 million. These figures
surpassed last year’s record viewership of 33.6 million. Furthermore, the combined unduplicated audience for all three games reached 133 million, marking the
second-highest total audience on Thanksgiving, surpassed only by last year’s numbers.

These figures paint a pretty one-sided picture, but the choice is much more nuanced. Comparing the NBA Christmas Day Games and NFL Thanksgiving Day Games comes
down to personal preference. Each tradition holds its own significance, adding to the diverse fabric of American sports culture. Whether one prefers the slam
dunks and three-pointers of the NBA or the hard-hitting action on the football field, both traditions offer a festive and entertaining way to celebrate holidays
with family and friends.

Are the NFL’s new decisions threatening the NBA’s Christmas Day dominance?
</item 98>

<item 99>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
A Harvard study shares that optimism reduces the risk of dying prematurely — from overcoming trauma, making the most of your opportunities to overall life
satisfaction, positivity makes a difference."

WASHINGTON PASTOR ACKNOWLEDGES THE PAIN OF PUTDOWNS AGAINST THE CHRISTIAN FAITH: ‘ASK GOD FOR COURAGE’

The pastor said he wrote his most recent book, "The Power of the Second Thought," to help people gain habits to strengthen their mental health.

Bradley graduated from Dartmouth College and was playing professional soccer when he became ill — something that took 10 years to fully recover from. He said
finding hope during that time was challenging but is how he changes his "hopeless first thoughts."

"I didn't have a roadmap for finding hope or the tools to handle the intensity of my loss and pain," he said.

FAITH DILEMMA IN FOCUS: ‘IT’S SUNDAY AND I HAVEN'T GONE TO CHURCH — WHAT DO I DO?'
</item 99>

<item 100>
Fundamental Investing: The Art of Relative Valuation (Business Line, 2023-10-14T15:38:28+00:00)
Portfolio podcast: The art of valuing stocks Portfolio podcast: The art of valuing stocks

Let there be no doubt, valuation experts like Aswath Damodaran and many successful hedge fund managers believe that absolute valuation (which we discussed in
the Big Story in bl.portfolio edition dated October 8) is the better way to arrive at the value of a stock.

However, due to a combination of complexities involved in building appropriate models, insufficient information, time constraints and also the fact that there
are hundreds of stocks you want to consider, it is just not possible to do a DCF ( discounted cash flow model) for all your stock investments, and hence
relative valuation as an approach to picking stocks too is well accepted and widely prevalent.

When you decide to buy or sell a stock based on its PE or P/B or EV/EBITDA or EV/Revenue or even EV/subscriber ratios, you are engaging in the art of relative
valuation.
</item 100>
=== END ITEM id=53e34266f3c84f21 ===
