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

=== ITEM id=067a253eab0dbcdf ===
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
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
The motto traces its roots to the Old Testament, the foundational text of Western Civilization.

"In God have I put my trust; I will not be afraid what man can do unto me," states Psalm 56:11. A substantially similar phrase appears in the Quran.

However, trust in God became encoded in both America's foundational spirit and foundational documents.

"We are all equal before God. Religion does not make someone better than another person." — Pastor Bradley

"We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights, that among
these are Life, Liberty and the pursuit of Happiness," reads the first principal listed in the Declaration of Independence.

FAITH DILEMMA IN FOCUS: ‘IT’S SUNDAY AND I HAVEN'T GONE TO CHURCH — WHAT DO I DO?'
</item 1>

<item 2>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
"America needs to come to her senses and realize the goodness of God."

There are numerous signs that individual welfare and social cohesion suffer as God becomes a part-time or non-existent guide in our lives and our nation.

"We can't compartmentalize God into one day, hour or place," said Pastor Bradley. "This relationship with our Maker is 24-7, as God is the source of our
strength, love, security and hope."

MICHIGAN SIBLINGS REUNITE WITH THEIR 3-YEAR-OLD BROTHER AFTER HIS 6-MONTH HOSPITAL STAY FOR CANCER TREATMENT

"In God We Trust" is not a uniquely Judeo-Christian American concept. Some form of it has been expressed by other cultures, nations and faiths throughout
history.

The motto traces its roots to the Old Testament, the foundational text of Western Civilization.
</item 2>

<item 3>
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
</item 3>

<item 4>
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
</item 4>

<item 5>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
There's something there for everybody, which is what makes the app so universally appealing.

‘Simple act of surrender’

Question: You've described an experience earlier in your life in which you prayed about leaving all of your anxieties and worries aside, and instead trusted
that God would take care of things — and then after that came the role of Jesus in "The Chosen" for you. Is there a larger message here for people, things that
others might learn from your experience?

Roumie: I think it all comes down to the simple act of surrender to God in a person's life. And I went through this in a very visceral, substantial and
transformative way in my life five years ago.

I literally was on my knees and I said, "Jesus, I surrender myself to you. Take care of everything." And He did.
</item 5>

<item 6>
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
</item 6>

<item 7>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
We do not have to believe, harbor or entertain negative first thoughts. We can be proactive by intentionally choosing our second thought."

It is no accident that the pastor's new book, his second, is called "The Power of the Second Thought."

It dives into the power of understanding that the first thoughts we have are not always the best — and that it's wise to take some time and get to the "second
thoughts," which can yield greater understanding.

STORYTELLER REVEALS HIS FAITH AT WORK: ‘I REFUSE TO TRY TO SCREW SOMEONE IN THE NAME OF BUSINESS’

Said Bradley to Fox News Digital in emailed comments this week, "How can we choose a positive attitude and approach during the day? Reject and replace!"
</item 7>

<item 8>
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
</item 8>

<item 9>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
Roumie: I've had so many people say they've cultivated a relationship with Jesus through prayer because they heard me talk about the app, or because they
watched "The Chosen" and then they started seeing this pop up in other places.

WHAT IS AN ADVENT AND WHAT DO ITS CANDLES MEAN DURING THIS HOLY SEASON?

And they've gotten introduced to the app and to a more deeply cultivated prayer life — and in some cases it's been absolutely transformative for people.

Some people who've never been to church started going to church. Some people who haven't been to church for 20 years have come back to the church. People have
converted — and all because they've fallen in love with the richness, the depth and the tradition of the Catholic Church.

And obviously [the Hallow app] is authentically Catholic, but it is for all Christians — Christians of all denominations. There's something there for everybody,
which is what makes the app so universally appealing.
</item 9>

<item 10>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
A Harvard study shares that optimism reduces the risk of dying prematurely — from overcoming trauma, making the most of your opportunities to overall life
satisfaction, positivity makes a difference."

WASHINGTON PASTOR ACKNOWLEDGES THE PAIN OF PUTDOWNS AGAINST THE CHRISTIAN FAITH: ‘ASK GOD FOR COURAGE’

The pastor said he wrote his most recent book, "The Power of the Second Thought," to help people gain habits to strengthen their mental health.

Bradley graduated from Dartmouth College and was playing professional soccer when he became ill — something that took 10 years to fully recover from. He said
finding hope during that time was challenging but is how he changes his "hopeless first thoughts."

"I didn't have a roadmap for finding hope or the tools to handle the intensity of my loss and pain," he said.

FAITH DILEMMA IN FOCUS: ‘IT’S SUNDAY AND I HAVEN'T GONE TO CHURCH — WHAT DO I DO?'
</item 10>

<item 11>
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
</item 11>

<item 12>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
The U.S. Congress voted to reaffirm "In God We Trust" as the national motto by a bote of 396-6 in 2011.

But faith in God today clearly faces challenges — with society at large likely suffering.

"I believe we are at a crossroads spiritually," said Pastor Bradley.

"God knows us completely and loves us perfectly. It’s good to have trust written on our currency, but what really matters is that it is written on our hearts."

CLICK HERE TO GET THE FOX NEWS APP

"We have wandered away from God in countless ways, including idolatry, materialism, pride and hatred."

He added, "May God have mercy on us in spite of our rebellion."
</item 12>

<item 13>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
Faith in God in the United States was not just a statement of religious faith, but a declaration of national identity and human equality.

God, the Creator in this case, was non-denominational — which itself became essential the principal of religious freedom in the United States.

"The motto doesn't nullify the freedom to choose faith. Nothing is forced," said the pastor.

NEW YORK VETERAN, 105, SHARES HER SECRET TO A FULFILLGN LIFE: FAITH, FAMILY AND ‘NO REGRETS’

"We are all equal before God. Religion does not make someone better than another person."

The Founding Fathers paved the way for a society that enjoyed both faith in a Creator and religious freedom.

Trust in God, as the source of individual liberty and a defense against abuses of man, were bedrock beliefs among the Founding Fathers, regardless of individual
philosophies.
</item 13>

<item 14>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
FIRST SUNDAY OF ADVENT IS A REMINDER TO ‘WATCH’ AND PREPARE FOR CHRIST'S SECOND COMING, SAYS FAITH LEADER

There are thousands of prayers on this app. And I'm instantly transported into a sacred space, no matter where I am.

No matter what, if you live in a major city or if you live in a place that's just really busy, you can pop on your headphones and connect to the app. You start
praying with a meditation and you're instantly just transported.

This is something that I've been so grateful for — and especially as we go into the hubbub and the busyness of the Christmas season, it's something that I'm
relying on daily, to be able to just cut through all that noise.

‘Transformative for people’

Question: Are people reaching out to you about your involvement with the app and asking you more about it?
</item 14>

<item 15>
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
</item 15>

<item 16>
'In God We Trust' essential to America's future as national faith appears to wane, says Washington pastor (FOX News - Lifestyle, 2023-09-26T09:10:29+00:00)
Trust in God has been a foundational principle of the United States since the days of colonial settlement.

The phrase "In God We Trust" has been an official statement of national faith since the Civil War and the official motto of the United States since 1956.

It remains just as essential today as the United States faces cultural upheaval with numerous signs that faith is waning, Pastor Jesse Bradley of Grace
Community Church in Auburn, Washington, near Seattle, told Fox News Digital this week.

WASHINGTON PASTOR ACKNOWLEDGES THE PAIN OF PUTDOWNS AGAINST THE CHRISTIAN FAITH: ‘ASK GOD FOR COURAGE’

"Abiding with God goes beyond and is more valuable than money, technology and entertainment," said Pastor Bradley, in a series of thoughtful comments when asked
to tackle the state of America’s relationship with God.

"The soul of a nation is the core, the essence and the deepest part of a country," he said.
</item 16>

<item 17>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
CLICK HERE TO GET THE FOX NEWS APP

So it's challenged me on that level.

But as it challenges me, it also allows me to go further in that relationship — and to deepen my prayer life.
</item 17>

<item 18>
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
</item 18>

<item 19>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Bradley said, "Positive thinking is relational, and there is no greater source of joy in our lives than God."
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=067a253eab0dbcdf ===

=== ITEM id=9143c9bce42a4268 ===
Gold sentences and facts:
Sentence 0: Also on Amazon Prime: Recommending Prisoner’s Daughter (December 5) is a bet on talent.
  Fact 0.0: Prisoner's Daughter is on Amazon Prime.
  Fact 0.1: Recommending Prisoner's Daughter (December 5) is a bet on talent.
Sentence 1: Most of us know in our gut that the Crimson Tide — the most talented team, on paper, in the sport — are one of the four best teams.
  Fact 1.0: Most of us know in our gut that the Crimson Tide are one of the four best teams.
  Fact 1.1: The Crimson Tide are the most talented team in the sport, on paper.

Retrieved items:
<item 1>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
In the CFP, Florida State would have gotten second-string quarterback Tate Rodemaker back with a month to prepare for a semifinal game.

Florida State was robbed.

And its head coach didn’t hide his disappointment.

“I am disgusted and infuriated with the committee’s decision today to have what was earned on the field taken away because a small group of people decided they
knew better than the results of the games,” Mike Norvell said in a statement. “What is the point of playing games?”

As difficult as it would have been, the right thing for the committee to do would have been to leave Alabama out. Most of us know in our gut that the Crimson
Tide — the most talented team, on paper, in the sport — are one of the four best teams. Alabama is certainly equipped to win the whole thing.

But Alabama — like peers Georgia and Ohio State, teams with a wealth of raw talent on their rosters — lost a game (at home). Better teams have been left out in
the past than this Alabama team because losses had consequences.
</item 1>

<item 2>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
A two-part space opera – the sequel is scheduled for next April – that Snyder originally pitched as a Star Wars spin-off, it’s a Seven Samurai-influenced epic
about a former soldier, Kora (Atomic Blonde’s Sofia Boutella), who recruits a group of mercenaries (Charlie Hunnam, Djimon Hounsou) to defend the farmers on a
moon threatened by the galaxy’s authoritarian ruler. Digital science-fiction spectacle is a given, but can Snyder deliver genuine emotional stakes? November
highlights: David Fincher hit the mark with his assured hitman drama The Killer, documentary Last Stop Larrimah was a fascinating outback mystery, Robbie
Williams was a star telling his own story, but prestige drama All the Light We Cannot See fell short. Binge Opal (BeBe Bettencourt), Christine (Maria Angelico),
Jeeet (Olivia Junkeer), Penny (Bryony Skillington) and Evelyn (Asher Keddie) in Strife. Credit: Binge My top Binge recommendation is Strife (December 6).
</item 2>

<item 3>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
It’s very easy to fathom why the committee couldn’t choose between Alabama and Texas. Alabama is a one-loss SEC champion that beat Georgia on Saturday, ending
the Bulldogs’ 29-game winning streak. Texas, a one-loss Big 12 champion, beat Alabama by 10 points in Tuscaloosa in September.

Many fans were hoping that the SEC would be left out entirely for the first time, but the committee — charged with picking the “best teams” — couldn’t ignore
what the ultra-talented Crimson Tide accomplished. But if Alabama goes, how could the committee leave the team out that beat it?

It couldn’t.

This is probably the path of least resistance. Outside of Florida State fans, the general population will move on convinced that the Playoff semifinals will be
more entertaining with more high-level teams. The best teams, as they say, won out.

The problem with choosing the best is that it’s entirely subjective and ultimately misleading given this is a sport that routinely features unpredictable
results and unforeseen runs.
</item 3>

<item 4>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Fresh from Wolf Like Me, Edgar Ramirez plays Macchiarini, while Mandy Moore (This is Us) is Benita Alexander, the journalist who got dangerously close to the
truth. November highlights: The final season of groundbreaking Canadian comedy Sort Of confirmed it as an under-the-radar gem, Scrublands was a tight Australian
crime thriller, and science-fiction fans got a spin-off with Orphan Black: Echoes. Amazon Prime Alan Ritchson returns in Reacher. Credit: Amazon Prime My top
Amazon Prime recommendation is Reacher (December 15). I am much heartened by the star of this American action series, Alan Ritchson, who decided that, despite
looking like an absolute unit in the show’s first season, he nonetheless needed to add even more muscle for these new episodes to convincingly depict Jack
Reacher.
</item 4>

<item 5>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Obviously, they’re going to belatedly bond in the face of increasingly fraught difficulties, but how that plays out will be guided by the performances of Brian
Cox (Succession) and Kate Beckinsale (Laurel Canyon) as father and daughter, and the direction of Catherine Hardwicke, who found something genuine in the first
Twilight movie before being replaced for the sequels by a succession of ill-equipped male filmmakers.

Advertisement

November highlights: The adult animated superhero drama Invincible returned with more cape fear, while the Bond franchise authorised a reality competition with
007: Road to a Million. Apple TV+ The Peanuts gang is back in The Snoopy Show - Happiness is Holiday Traditions. Credit: Apple TV+ My top Apple TV+
recommendation is The Snoopy Show: Happiness is Holiday Traditions (December 1). Just quietly, over the past two years Apple TV+ has been producing a nourishing
stream of animated Snoopy content that is faithful to Charles M Schulz’s beloved comic strip, Peanuts.
</item 5>

<item 6>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The credit he banked from starring in the Hangover comedies, Silver Linings Playbook, and American Sniper let Cooper co-write, direct and star in the 2018 hit A
Star is Born. He now fills the same three positions in another movie about a tormented musician: the superstar American conductor and composer Leonard
Bernstein. Cooper bristles at the term biopic, and instead the film focuses on Bernstein’s conducting, his nurturing marriage to Felicia Montealegre (Carey
Mulligan), and his parallel relationships with male lovers. There’s no Shallow to be found here, but Cooper appears to inhabit Bernstein across decades and the
film is primed for the Academy Awards.

Advertisement

Also on Netflix: Few shows recently have cast a spell as intense as Yellowjackets (December 15), a now-and-then horror thriller about a group of deeply divided
40-something women forced to confront the grim but unspoken reality of how they endured 18 months marooned in the Canadian wilderness as teenagers.
</item 6>

<item 7>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The question is whether it’s ludicrous fun or just sappy shenanigans? Wahlberg’s Dan Morgan, who has to go on a Las Vegas road trip with his blissfully unaware
family after his cover is blown, dispatching goons while carrying his youngest in a BabyBjorn and stunt driving in a family minivan are positive signs. Michelle
Monaghan (True Detective) plays Mrs Morgan, who quietly thinks her husband is a little vanilla, and the fine Irish actor Ciaran Hinds (There Will Be Blood) goes
full villain. November highlights: The Buccaneers placed a modern teen lens on Edith Wharton’s period marital drama, while Godzilla and pals returned for
Monarchy: Legacy of Monsters and space race alternate history For All Mankind reached the 21st century.

Advertisement
</item 7>

<item 8>
Looking for a book to read? Here are 14 tips for October (The Sydney Morning Herald, 2023-10-01T21:04:20+00:00)
Killing for Country: A Family Story

David Marr, Black Inc., $32.99. October 3 How would you feel if, while doing a bit of genealogical research, you discovered that you were descended from
professional killers of Aboriginal people? If you’re someone such as David Marr, who has “been writing about the politics of race all my life. I know what side
I’m on”, it prompts this confronting investigation of the Native Police and his family connections through his great-great-grandfather. He describes it as “an
act of atonement, of penance by storytelling”. It’s a timely, vital story.

Unfinished Woman

Robyn Davidson, Bloomsbury, $34.99. October 3 You’ve read the book, you’ve seen the film – Tracks – but here is the story of Robyn Davidson’s life from
childhood, largely avoiding that trip across the desert with her camels, and beyond to a life of more travel, houses, lovers and family.
</item 8>

<item 9>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The high-school students of season one, Oly (Nathalie Morris) and Santi (Carlos Sanson Jr), who were thrown together when a hook-up turned into a teenage
pregnancy, are now a career woman and stay-at-home dad while their daughter, Jacinda (Ava Cannon), is in primary school. Bump tugs at the heartstrings, but with
hard-earned understanding and a feel for the contrary demands of family. Please keep it coming. Also on Stan: Revealed: Ben Roberts-Smith Truth on Trial
(December 10) is a feature-length documentary that provides the inside story to one of Australia’s most contentious and headline-making pieces of investigative
journalism: the five-year quest to unearth the truth behind rumours that the country’s most decorated living soldier, Ben Roberts-Smith, committed war crimes in
Afghanistan.
</item 9>

<item 10>
Looking for a book to read? Here are 14 tips for October (The Sydney Morning Herald, 2023-10-01T21:04:20+00:00)
She idolised him, and she loved physics. But events intervene and the studious Hannah is forced out of Germany to a new, secretarial life in the US. But this is
a Matthew Reilly novel – he’s a film director now as well – and Hannah becomes some sort of spy and action hero, getting involved with all the major events and
players of the years between the end of World War I and II – prohibition, gangsters, Nazis, and more. It’s a lot of crash-bang-wallop fun and Reilly fans will
love it.

The Seven

Chris Hammer, Allen & Unwin, $32.99. October 3 It’s hard to believe that Scrublands, Chris Hammer’s first crime novel, was published only five years ago. Since
then, the former journo has followed the crime writer’s timetable of a book a year.
</item 10>

<item 11>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The Seminoles were the ones left feeling cheated.

And with that one decision, the committee didn’t just choose teams in a given year. It revealed to the world the ugly truth about college football — this sport
is a beauty contest where decisions on which teams can win the national title are sometimes made as much in a cozy hotel boardroom in Grapevine, Texas, as they
are on the actual field.

The Playoff field is as follows: 1. Michigan, 2. Washington, 3. Texas, 4. Alabama.

Michigan and Washington made it through the season unscathed. Texas lost a nail-biter in its rivalry game to Oklahoma, and the Longhorns, wait for it, beat
Alabama.

We wouldn’t be having this discussion if Florida State’s star quarterback, Jordan Travis, didn’t break his leg two weeks ago. But the Seminoles team that just
beat Louisville 16-6 in the ACC Championship Game was relying on a third-string quarterback. The win was far from impressive.
</item 11>

<item 12>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Adapted from Lee Child’s wildly successful novels about an off-the-grid former US military policeman – somehow the diminutive Tom Cruise played the role in a
pair of movies – Reacher is an uncomplicated guy: he fixes wrongs with two fists and zero concerns. If anything, the first season was too subtle, so an even
larger Reacher who drops deadpan one-liners while having access to a missile launcher seems promising. And I’m taking the under for the proposition of whether a
ripped Reacher sheds his shirt within three episodes. Also on Amazon Prime: Recommending Prisoner’s Daughter (December 5) is a bet on talent. This domestic
drama has a familiar outline, with an ageing and terminally ill criminal having his sentence commuted on the grounds that he lives with his estranged daughter,
a single mother and Las Vegas waitress struggling to make ends meet and connect her son with a positive role model.
</item 12>

<item 13>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 13>

<item 14>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
Better teams have been left out in the past than this Alabama team because losses had consequences.

Alabama’s loss to Texas didn’t have a consequence because we’re enamored with the SEC and what it means to beat Georgia. It didn’t matter that Alabama — though
perceived to be an entirely different team in September — lost to the Longhorns. That game could have been a Playoff game in September. It turns out it was an
exhibition.

There are plenty of people who are against the expansion of the field to 12 because of the sanctity of the regular season. But if the games in the regular
season aren’t going to matter when it comes to picking the final four, then there are no consequences for expanding to 12.

Advertisement

The regular season didn’t decide who made it this year. Thirteen people did.

The games mattered. The results didn’t.

(Photo of Mike Norvell: Isaiah Vazquez / Getty Images)
</item 14>

<item 15>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
With stories in The Age and Sydney Morning Herald, as well as on 60 Minutes, journalists Nick McKenzie and Chris Masters pushed to bring the truth to the
public, navigating divisions in the SAS and eventually the defamation trial that Roberts-Smith brought to court and lost. It’s been a compelling saga, and Dora
Weekley’s documentary should include hitherto unknown details and unheard commentary.

Advertisement

I still haven’t got over the nightmarish sounds of a spinal surgery going very wrong in the first season, but nonetheless Dr Death (December 22) is back for a
second serve of malpractice and monstrous medical egos. This American true crime drama is now an anthology. Every season is a different doctor whose abuse of
privilege posed a criminal risk to their patients. The new season will cover Paolo Macchiarini, an Italian surgeon and researcher who was accused of laboratory
fraud and manipulative behaviour.
</item 15>

<item 16>
‘Mass breach of privacy’: TikTok under fire for tracking users online (The Age, 2023-12-25T18:00:00+00:00)
Similar data is sent to Google and Meta, but only after “I consent”, for example, has been ticked. “When The Age and Sydney Morning Herald alerted us to this
issue, we immediately commenced a review of our privacy policy and removed the TikTok pixel from our website. Our investigations are continuing as a priority.
“Like many health organisations, Beyond Blue uses tools such as pixels to help us deliver safe and relevant content to people online.”

A Sportsbet spokesman said: “We use advanced matching, and that’s consistent with targeting advertising methods that a lot of companies use. Our understanding
is they don’t decrypt or use hashed data that has been shared with them.” Loading Kmart did not respond to requests for comment. The tests by this masthead
found that for Google and Meta’s tracking pixels, email addresses and phone numbers were sent to Google and Meta only after a user had consented to the
websites’ privacy policies.
</item 16>

<item 17>
Looking for a book to read? Here are 14 tips for October (The Sydney Morning Herald, 2023-10-01T21:04:20+00:00)
His latest brings back Nell Buchanan and Ivan Lucie, whom we met in Treasure & Dirt and Tilt, for a case of murder involving one of the seven families who rule
the Yuwonderie district like a fiefdom. You can expect dark secrets to emerge and herrings to be red.

Life as We Knew it

Aisha Dow & Melissa Cunningham, Scribe, $35. October 3 This account of how the pandemic affected Australia is a timely publication coming only a few days after
Daniel Andrews, the man who approved probably the world’s longest cumulative lockdown, left office. While many people may not want to revisit those stressful
years, Aisha Dow and Melissa Cunningham, journalists with Nine newspapers, manage to make this a riveting story of discovery, dismay, and recovery. Ahead of the
government’s impending inquiry, you might find some answers here.
</item 17>

<item 18>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Netflix gets a buzzy show the vast majority of its subscribers have never had access to, while Paramount+ earns a rights payment and broadens the audience for
Yellowjackets, which has a third season commissioned. Streaming’s walls are crumbling. That said, there are still plenty of promising new shows and movies, most
of them exclusive to their services, debuting in December. Whether you’re after an awards season blockbuster (Netflix’s Maestro) or an Australian comic-drama
(Binge’s Strife), your watchlist should be well loaded. Netflix Bradley Cooper stars as legedary conductor-composer Leonard Bernstein in Maestro. Credit: Jason
McDonald/Netflix My top Netflix recommendation is Maestro (December 20). Not since Warren Beatty in the late 1970s has a Hollywood leading man so completely –
perhaps obsessively – given themselves over to filmmaking as Bradley Cooper.
</item 18>

<item 19>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The supporting cast includes Matt Day (Rake) and Jonathan LaPaglia (The Slap).

Advertisement

Also on Binge: I won’t spoil it, but there was a nerve-shredding cliffhanger in the first season of Vigil (December 11) that I still think about far too often.
That’s a pretty strong indicator that this Scottish crime thriller, where a police detective was assigned to a murder investigation on board an on-duty British
nuclear submarine, pushed the right buttons. The show’s second season stays on dry land but retains the military focus: when an attack drone demonstration at a
British army base goes tragically wrong, Detective Chief Inspector Amy Silva (Suranne Jones, Gentleman Jack) and her now pregnant partner, Detective Sergeant
Kirsten Longacre (Rose Leslie, Game of Thrones), are called in to investigate. Expect a fast pace and significant twists – this series doesn’t do quiet
contemplation.
</item 19>

<item 20>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Credit: Binge My top Binge recommendation is Strife (December 6). It’s not a direct adaptation, but this new Australian comic-drama about a woman trying to keep
up with her own life is based on Mia Freedman’s 2017 memoir, Work Strife Balance. Asher Keddie, who has previously summed up the conflicting demands on
professional women in Offspring and Paper Giants: The Birth of Cleo, plays the fictional Evelyn Jones, a blogger who strikes a chord and becomes an online
publisher and media commentator just as her marriage is coming apart. Evelyn keeps getting pulled in every direction, a situation that should be both comically
rich and smartly telling in the hands of the show’s creator, Sarah Scheller, who previously put together the terrific motherhood comedy The Letdown (currently
on Netflix). The supporting cast includes Matt Day (Rake) and Jonathan LaPaglia (The Slap).
</item 20>
=== END ITEM id=9143c9bce42a4268 ===
