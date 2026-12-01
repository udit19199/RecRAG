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

=== ITEM id=f64c4ef3ad387a09 ===
Gold sentences and facts:
Sentence 0: From Netflix: Jess and Bill Walker are doing their best to keep their family connected as their children grow older, more independent, and more distant.
  Fact 0.0: The Netflix description states that Jess and Bill Walker are doing their best to keep their family connected.
  Fact 0.1: Jess and Bill Walker are doing their best to keep their family connected as their children grow older.
  Fact 0.2: Jess and Bill Walker's children are growing more independent.
  Fact 0.3: Jess and Bill Walker's children are growing more distant.
Sentence 1: Speaking of the Christmas season, McLean — born in New Rochelle, New York — said that "the holidays are a time for families to come together.
  Fact 1.0: McLean spoke about the Christmas season.
  Fact 1.1: McLean was born in New Rochelle, New York.
  Fact 1.2: McLean said that the holidays are a time for families to come together.

Retrieved items:
<item 1>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
The study authors concluded that digital engagement – whatever the device – protects the brain. These findings reflect earlier studies that discovered that
older people who made active use of technology were less likely to get dementia.

Dr Eamon Laird, researcher in health and ageing at Limerick university, agrees that we should be encouraging older parents to try new things. And the further
out of their comfort zone they feel, the better. “It’s always good to keep the mind active and fresh,” he told me. “New challenges can help build and maintain
new brain connections and can be good for brain and overall health.”

If older people use technology to keep in touch with extended family and friends, that’s a double whammy. When my 84-year-old mother recently joined Instagram,
she not only expanded her grey matter but she also found an effective means of staying in touch with her grandchildren.
</item 1>

<item 2>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
However, during an appearance on the Today show on 16 October, Jada clarified to Hoda Kotb that she and the Suicide Squad actor are “working hard” and are
“concentrating on healing” to get their relationship to a better place.

“There’s no finding another great love, and I think that’s the point,” she said. “It’s like we are in a place now that we are in a deep, healing space. And we
are really concentrating on healing the relationship between us.”

The Girls Trip star continued: “There’s no divorce on paper. We really have been working hard. That’s the whole thing. We are working very hard at bringing our
relationship together. Back to a life partnership.”
</item 2>

<item 3>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
While it’s often viewed as a day for Americans to express what they’re grateful for, that doesn’t mean that everyone will celebrate. More specifically, the
event has been viewed as deeply controversial over the years, due to the contentious history of the first Thanksgiving celebration in the 17th century.

The holiday has been linked to instances of cultural appropriation, with some Americans believing that its history is frequently white-washed, prompting them to
condemn or ignore Thanksgiving as a whole.

However, the holiday itself has inspired another tradition of Friendsgiving – which can be held before, during, or even after the 23rd of November this year.
The activity typically consists of a celebration with close pals since some Americans don’t have the opportunity to return home for the holidays.

Over the years, people have celebrated Friendsgiving in a similar vein as Thanksgiving, with everyone sitting around the table for one big feast. It’s also
often done in a potluck style, with each guest bringing their own dish to contribute.
</item 3>

<item 4>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

If you’re in the midst of a new relationship this holiday season, you may be faced with the opportunity to introduce your significant other to your family.
However, it’s likely you’ve found yourself mulling over an array of reasons why the holidays may not be the right time for such an introduction.

The holiday season is often perceived as the most wonderful time of year, but that’s not necessarily the case for everyone.
</item 4>

<item 5>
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
</item 5>

<item 6>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“I’d recommend pulling your partner aside and saying: ‘How are we doing?’ Like a temperature check,” she added. “Those are points where the two of you can come
and remind each other: ‘We are a team in this.’ Or, the two of you could go on a walk and separate from the family, just for a little bit of time to reset
within the relationship.”

During the holiday season, your partner may be seeing how you interact with your family for the first time. But that’s not necessarily a bad thing, according to
the relationship experts. “I think introducing a significant other to family is a really vulnerable act, and that vulnerability is going to be what allows for
greater intimacy,” Lurie said. “When your significant other sees you with your family, they may see another side of you that they may not have had access to
before.”

(Getty Images)

On the other hand, your partner could learn that your relationship with your parents and extended family members is complex.
</item 6>

<item 7>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
They come in a range of colours to suit your style and are made from pure GCS-certified yarns to take the chill off your feet. And seeing as everyone loves cosy
socks at Christmas, we think they’re also a great choice for gifting.

For even more cosiness we think you should consider this Faux Fur Throw, made from soft and silky recycled fibres, and matching Soft Fur Hot Water Bottle. They
give so much cuddle comfort on chilly winter evenings that you won’t mind how long spring takes to come around.

Mix old traditions with new rituals

(The White Company)

We all have traditions that are handed down through generations – things like opening the sloe gin after the last day of work or a ceremonial placing of the
star on top of the Christmas tree. This year, why not start a new ritual such as a designated ‘morning in bed’ or an ‘afternoon pyjama party’, to make sure that
Christmas is done your way.
</item 7>

<item 8>
Mysterious dog respiratory illness: What to know (Yahoo News, 2023-11-21T20:37:35+00:00)
“Or hire a dog walker,” he added. “It might not be perfect, but it’s better than nothing. Also, you might want to consider having Thanksgiving at home.”

Ultimately, your dog might be happier at home with a house sitter or a dog walker stopping by multiple times during the day than going to a kennel, Jandrey
said.

“It’s best to leave them in their own environment,” he added.

This article was originally published on NBCNews.com
</item 8>

<item 9>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
[laughs] Adam Conover, who is one of my dear, dear friends and also remains pretty mixed about digital versus traditional entertainment, he’s not sure where he
wants to fall in terms of those those relative opportunities. He’s like, The thing about digital is you create for yourself a jail, and then you have to live in
that jail forever, because your audience wants that from you, again and again and again. Whereas in traditional media, you have a certain amount of seasons, and
maybe you get canceled, then you move on to something else.

I think Brennan and I both are in jail right now. The way in which we’re lucky is we both jailed ourselves inside anthology series.

Mulligan: Yeah.
</item 9>

<item 10>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
AS THE JOY OF CHRISTMAS NEARS, FOUR FAITH LEADERS REVEAL ADVENT'S BLESSINGS: ‘WE LOOK FORWARD WITH HOPE'

On Christmas Day, 1863, the Civil War was a ravaging storm, ripping a gashing hole in the fabric of the Republic — while at the same time Longfellow suffered
from personal tragedies.

Fanny, his wife of 18 years and the mother of his six children, had died in a fiery accident in their home after her dress caught fire from a lit candle.
Longfellow's son Charlie was critically injured fighting for the Union army near Washington, D.C.

So on that day, the sound of the church bells heralding Christmas seemed to mock the very thought of "peace on Earth."

Yet through his personal grief and the torment of a war that would claim nearly a million lives, Longfellow penned his famous poem that has become a Christmas
carol for the ages, "I Heard the Bells on Christmas Day."
</item 10>

<item 11>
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
</item 11>

<item 12>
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
</item 12>

<item 13>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Aunt May has just gotten out of the hospital, and even noted jerk “Flash” Thompson has given Peter hell for how awful he’s been acting.

Peter, attempting to make things right, opts to cook the Thanksgiving meal all by himself, but mostly succeeds in ruining the kitchen. No worries — Gwen Stacy
and her father, along with a recuperating Aunt May and her doctor, all help out, and the episode concludes with a pleasant dinner. There are no big turns or
twists, aside from Aunt May revealing that she’s publishing a cookbook. It’s just simple, earned solace in a life marked by chaos. Peter even gets a kiss from
Gwen on his porch, a sequence conducted with a John Hughes sense of satisfying romantic flair.

Various Spider-Man comics have also dabbled in seeing what Thanksgiving looks like when you’re young and arachnid-themed, but real life has associated
Spider-Man with the holiday, too. Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade.
</item 13>

<item 14>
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
</item 14>

<item 15>
Faith dilemma: How effective is positive thinking when life gets difficult? Pastor weighs in (FOX News - Lifestyle, 2023-10-28T09:00:12+00:00)
Bradley said, "Positive thinking is relational, and there is no greater source of joy in our lives than God."
</item 15>

<item 16>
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
</item 16>

<item 17>
Power struggle in one of Canada’s wealthiest clans has sister accusing chairman brother of ‘vendetta’ (Fortune, 2023-10-12T22:22:46+00:00)
The Shaw takeover finally closed on April 3 of this year, and the Rogers siblings engaged in talks “intended to resolve all issues between us,” Rogers-Hixon
stated in an affidavit. “I was hopeful all issues could be resolved without negative publicity.” But those negotiations collapsed last month, she said.

It isn’t clear from the court filings whether the discussions included the possibility that any Rogers family members would sell their stake in Rogers
Communications, leave their roles at the company, or exit the family trust that controls almost all of the voting shares of the public company.

“This matter should be resolved privately,” Rogers Communications spokesperson Sarah Schmidt said by email. “We’ve demonstrated that we will not be distracted
by these actions — we have significant momentum in the market, our merger is tracking ahead of plan, and we remain squarely focused on doing what’s right for
our customers and stakeholders.”
</item 17>

<item 18>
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
</item 18>

<item 19>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
It can help you feel better — but we have to get over things. We have to get over stuff. Like our grandparents and our parents did — they got over things.
People are going to experience things, but they need to get over them."

Of the enduring force and affect of music, McLean added, "Think of 9/11. Buildings were toppling over. New York City was closed down. Terrible. But you can't
close music down. A song exists on a record, of course, but then it exists in the minds of millions of people. And so it's a monument, in a way. It's a very
powerful thing."

"You can't close music down. A song exists on a record, of course, but then it exists in the minds of millions of people."

And "I realized when I was young guy that I didn't want to be a poet.
</item 19>

<item 20>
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
</item 20>

<item 21>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
ADVERTISEMENT Article continues below this ad

The Milwaukee Bucks and the New York Knicks get the festive proceedings underway at Madison Square Garden. Furthermore, the Warriors are scheduled to face the
reigning champions, the Denver Nuggets. Apart from these two intriguing matchups, the league has also scheduled Lakers vs Celtics, Heat vs Sixers, and Suns vs
Mavs for Christmas. With only a few hours left until the tip-off, fans can kick back and enjoy the NBA with friends and family on the joyous occasion that is
Christmas.

Watch this Story: Chris Paul annihilates Scott Foster after the controversial call, ‘Don’t use a tech to get your point across’
</item 21>

<item 22>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
"I'm thinking I found my birth parents and my half-siblings," Bazella said. "It's like the story was kind of over in 1983."

PARENTS WELCOME 14-POUND BABY, THE LARGEST ON RECORD SINCE 2010: 'EVERYBODY WAS MAKING BETS'

Adopted at nine months old, Bazella had been raised by kind and loving parents, the Petersons, in Edina, Minnesota.

When she was a child, Bazella learned through her adoptive parents that she was adopted in 1961, nearly one year after being born at Booth Memorial Hospital —
now known as the Booth Brown House Youth Shelter — in St. Paul, Minnesota, to 18-year-old parents who were unmarried.

TRENDIEST BABY NAMES OF 2023 REVEALED AS LIAM IS KNOCKED OFF NO.
</item 22>

<item 23>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
"I’ve spent a lot of time dealing with the healing part of it," Bazella said.

"I think it kind of gives people hope that miracles are still going on, and the world needs to hear that right now. So that’s part of the reason I’ve stepped
out and told my story now."

HOLOCAUST SURVIVOR IS FINALLY REUNITED WITH THE FAMILY THAT SAVED HIS LIFE

When Bazella was five years old, her parents, Walter and Ila Peterson, told her she was adopted.

"I finally feel at peace with everything, which is really nice." — Diane Bazella

That was the start of her quest to locate her birth parents, and in the 1980s she did just that.

Bazella spent the next 39 years trying to bond with the woman whose name appeared on her birth certificate as well as those she thought were her biological
family.

"I'm thinking I found my birth parents and my half-siblings," Bazella said.
</item 23>

<item 24>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Obviously, they’re going to belatedly bond in the face of increasingly fraught difficulties, but how that plays out will be guided by the performances of Brian
Cox (Succession) and Kate Beckinsale (Laurel Canyon) as father and daughter, and the direction of Catherine Hardwicke, who found something genuine in the first
Twilight movie before being replaced for the sequels by a succession of ill-equipped male filmmakers.

Advertisement

November highlights: The adult animated superhero drama Invincible returned with more cape fear, while the Bond franchise authorised a reality competition with
007: Road to a Million. Apple TV+ The Peanuts gang is back in The Snoopy Show - Happiness is Holiday Traditions. Credit: Apple TV+ My top Apple TV+
recommendation is The Snoopy Show: Happiness is Holiday Traditions (December 1). Just quietly, over the past two years Apple TV+ has been producing a nourishing
stream of animated Snoopy content that is faithful to Charles M Schulz’s beloved comic strip, Peanuts.
</item 24>

<item 25>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
Are the NFL’s new decisions threatening the NBA’s Christmas Day dominance?

The enduring success and importance of Christmas Day games suggest that this 77-year-old tradition will continue for the foreseeable future. However, the NFL’s
recent decisions could threaten the NBA’s stronghold on Christmas. Traditionally, the NFL has avoided Christmas Day games that fall outside of their
broadcasting window. However, last year the NFL averaged 22.1 million viewers on Christmas Day games, and 2023 could be even bigger.

via Reuters REUTERS/Kai Pfaffenbach |

The NFL has lined up a mouth-watering slate for Christmas. Superstars like Patrick Mahomes, Brock Purdy and Jalen Hurts are all set to take the field on
Christmas. According to some estimations, the NFL’s total viewership during the festive period could outperform that of the NBA by almost 75 million viewers.
This creates a huge dilemma for the NBA, as traditionally they have maintained a firm grip on Christmas.
</item 25>

<item 26>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
She’s been looking into gifting a used book to her dad and because she loves painting and already has all the tools, she’s working on a painting for her mom.

Other affordable alternatives can be sending hand written notes to your loved ones, buying from thrift stores, hosting a cookie bake off or simply spending
quality time with your family.

___

The Associated Press receives support from Charles Schwab Foundation for educational and explanatory reporting to improve financial literacy. The independent
foundation is separate from Charles Schwab and Co. Inc. The AP is solely responsible for its journalism.
</item 26>

<item 27>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Elsewhere in the podcast, the brothers revealed the one person who was most delighted to see famous musicians, actors, and professional athletes all coming
together for Sunday’s game was none other than “Mama Kelce,” aka Donna Kelce. On 1 October, the NFL players’ mother travelled from Philadelphia to New Jersey to
watch both her sons play football on the same day.

“She’s been on top of the f***ing world, man,” Kelce told his older brother. He also acknowledged how his mother seemed to be loving the new guests in her
family suite, watching her son play along with her. “I know mom enjoyed it,” Kelce confessed.

“I shot her a text. I didn’t get a chance to see her, so I shot her a text right after the game on the bus ride to the airport and was like: ‘Hey, mom, sorry I
didn’t get to catch you before I left but I hope you enjoyed the game,’” he continued.
</item 27>

<item 28>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
We suspect this Scent Stories Hamper will go down well with any recipient, with candles, hand wash, diffusers and more wrapped up in a hand-woven basket. The
scents of myrrh, fir tree and Nordic wood will have your lucky recipient breathing in the magic of Christmas through a swirl of seasonal aromas.

Enjoy the in-between days

(The White Company)

We all lose track of time over Christmas, not sure what day it is or questioning if it’s OK to eat mince pies and brandy butter for breakfast. But there’s still
plenty of time for fun and relaxation – a visit to see old friends, a quiet walk in the frosty woods and, of course, the fizz and sparkle of new year parties.

To help you get out of the house, even on the coldest mornings, this Down Filled Oversized Puffer Coat will keep you warm and help to make you look and feel
great, despite the excesses of Christmas.
</item 28>

<item 29>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
In addition, a new children's book based on his song "Vincent" ("Starry, Starry Night") is in the pipeline and there's been a great deal of renewed interest in
"Vincent," his tribute to tortured artist Vincent van Gogh, he said.

"Vincent" was the second single off his "American Pie" album. The song was a hit both in the U.S. and the U.K., landing at No. 1 on the singles chart in
England.

On social media even in 2023, fans of the song continue to pour out personal feelings and insights about it — with some even saying they've broken down in tears
upon hearing the song again after many years.

"I am here to tell you: [People] do feel things, but they don't have anybody out there who's giving them anything to feel."

McLean said, "I want to share something on this point.
</item 29>

<item 30>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
These parents, said Keeley, "subconsciously compensate for a lack of self-worth and validate their role as a [parent] by creating too much busyness in their
life."

She said that "all that results from a mom who runs herself into the ground is just that: a mom who runs herself into the ground."

DELICIOUS CUT-OUT SUGAR COOKIES FOR CHRISTMAS: TRY THE SIMPLE RECIPE

She added, "If this is you, take a breath, put away the to-do list and ask yourself, ‘What would I have to believe in order to have a relaxed and joyful
Christmas?’ Maybe we can use that as a guide to sit back and relax."

4. Griping like the Grinch

Parents should be sure not to be "grinchy" around their kids amid holiday stress, Keeley said.

Children up to the age of 9 process information egocentrically, she said — which means if there’s a problem, they see themselves as the cause.
</item 30>

<item 31>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The question is whether it’s ludicrous fun or just sappy shenanigans? Wahlberg’s Dan Morgan, who has to go on a Las Vegas road trip with his blissfully unaware
family after his cover is blown, dispatching goons while carrying his youngest in a BabyBjorn and stunt driving in a family minivan are positive signs. Michelle
Monaghan (True Detective) plays Mrs Morgan, who quietly thinks her husband is a little vanilla, and the fine Irish actor Ciaran Hinds (There Will Be Blood) goes
full villain. November highlights: The Buccaneers placed a modern teen lens on Edith Wharton’s period marital drama, while Godzilla and pals returned for
Monarchy: Legacy of Monsters and space race alternate history For All Mankind reached the 21st century.

Advertisement
</item 31>

<item 32>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
Even if you have a problem, if you have a great sense of humor, if you say something you can’t take back [you] usually have some crazy way of getting out of
it," Parton remarked.

NICOLE KIDMAN, KEITH URBAN OSCARS PDA HEATS UP RED CARPET

Keith Urban and Nicole Kidman

Keith Urban and Hollywood actress Nicole Kidman have a few rules that keep their union strong.

While the couple have been married for 17 years, Urban gave a glimpse into their long-lasting relationship and shared that it is not always easy managing his
career with his personal life.

The rule that works for them? "It’s always family first."
</item 32>

<item 33>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 33>

<item 34>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
This led to her first book, “Hidden Genius: The Secret Ways of Thinking That Power the World’s Most Successful People.”

Book recommendation: “It’s What I Do: A Photographer’s Life of Love and War,” by Lynsey Addario

War photojournalist Lynsey Addario has covered every major conflict and humanitarian crisis on the planet. As she sees the destruction and the pain through the
lens of her camera, her images translate that intense emotion to people across the globe. Her memoir ‘It’s What I Do’ is the story of how she risks her life to
tell the stories of ordinary people living in extraordinarily dangerous places. In the chaotic times we’re living through right now, it’s a memoir that
documents the human cost of war. Despite witnessing so much tragedy and brutality, she has never lost her ability to see the good in humanity. My favorite quote
from the book is: “I choose to live in peace and witness war—to experience the worst in people but to remember the beauty.”
</item 34>

<item 35>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
White House deputy chief of staff Jen O’Malley Dillon told Axios that the administration is trying to not only reach young people, but “people whose main way of
getting information is digital.”

“If you’re not going to be directly on the platform, having surrogates — whether those be influencers, celebrities, normal people — do the messaging, that’s
likely going to be reaching people at a more personal level anyway,” Henry said.

“Everyone has a vested interest, for the most part, in what the president of the United States has to say, but if it’s your friend, if it’s this person you’ve
followed for five years, you have a vested interest that’s a little bit more personal. Usually that’s more effective.”

The “influencer army” strategy could be legally and ethically murky when influencers are paid to spread political messaging, potentially skirting both federal
campaign ad laws and platform rules. TikTok bans political ads, and in recent elections, cracked down on posting sponsored political content.
</item 35>

<item 36>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
“So there are two possible outcomes. One, we are going to be together ‘til death, or two, I am dead.”

Speaking to The Independent, Lucas noted that while it’s important for both parties to be invested in their relationships, promising not to get a divorce could
spark feelings of resentment down the line. Fans aren’t fully aware of why Will and Jada made that promise to each other, but the dating coach believes that an
agreement like theirs could create a false narrative about a divorce.

Jada Pinkett Smith y Will Smith (Getty Images)

“Getting divorced shouldn’t feel like a taboo because people grow apart and that’s fine,” he explained. “People get stuck in relationships because of their
friends and family or societal pressure, and they worry about getting divorced. They think a divorce has a stigma to its name, which it doesn’t, and they push
aside the fact that they still essentially feel trapped with someone they don’t want to be with.”
</item 36>

<item 37>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Time for the main event…

(The White Company)

It’s the moment we’ve all been waiting for and, let’s be honest, not everything will go to plan. There may be squabbles and you may not have got round to making
your own Christmas pudding. But there’s so much more to enjoy and you’ll learn to appreciate that, whatever happens, your Christmas will be wonderful just the
way it is.

Of course, it’s kids that make Christmas extra special, and with The Little White Company you’ll find great gifts for the youngest members of the family besides
those friends with newborns. We love their Jingles Reindeer Comforter which is made from recycled fibres and has a squidgy red nose and felt antlers for an
all-over soft and soothing feel.

The White Company also has plenty of affordable gifts for grown ups that make great stocking fillers or presents for those surprise visitors.
</item 37>

<item 38>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Prior to sharing the video, Smith showed his support for his partner and her success in a statement toThe New York Times. During the interview, the outlet noted
that Smith said his wife’s memoir “kind of woke him up” and that he has now realised she is more “resilient, clever and compassionate than he’d understood”.

“When you’ve been with someone for more than half of your life, a sort of emotional blindness sets in, and you can all too easily lose your sensitivity to their
hidden nuances and subtle beauties,” he added.

In an interview with People published on 10 October, Jada first revealed that she and her husband were living separately. “We’ve been doing some really
heavy-duty work together,” she said. “We just got deep love for each other and we are going to figure out what that looks like for us.”
</item 38>

<item 39>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
At its best, you really can feel the Force around you. —CA

31. Connections

Developer: The New York Times

Where to play: Android, browser, and iOS

After the acquisition of viral hit Wordle, The New York Times’ Crossword ecosystem leveled up to full-fledged attention competitor — NYT is a media company with
a gaming platform. And its staff of puzzle writers and editors are not stooping to mind-numbing mobile content to keep the expansion going. Connections, its
latest title to pair well with morning coffee, is one of the year’s best games.

Connections offers you a grid of 16 words and a mission: Detect the common threads between four different sets of words without embarrassing yourself. The
grouping logic ranges from simple (“animals”) to silly (“synonyms for farting”) to sneaky (“countries when the letter ‘A’ is added”).
</item 39>

<item 40>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
Will and Jada with their son Jayden in 2003 (Getty)

2013: Jada denies open marriage rumours (sort of)

After a quiet decade and a half making movies and raising their children, Jada took to Facebook to address rumours she and Will were in an open relationship.

She wrote: “Here is how I will change my statement... Will and I BOTH can do WHATEVER we want, because we TRUST each other to do so. This does NOT mean we have
an open relationship... this means we have a GROWN one.”

2015: Will addresses divorce rumours

Will addresses persistent separation rumours by clarifying the pair were not getting a divorce.

“Under normal circumstances, I don’t usually respond to foolishness. But, so many people have extended [to] me their ‘deepest condolences’ that I figured -
‘What the hell… I can be foolish, too!’” he wrote on Facebook at the time.
</item 40>

<item 41>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
"I do remember the day I had to give her up," Geerts told Fox News Digital.

"I got to name her and I got to dress her. There was a lady there to take her away, and she was kind of shaky and it scared me because I didn’t want her to pick
her up."

Geerts said she thought about her daughter every single year on her birthday.

Now that the two have met, they've been getting together several times a year, either in California or Minnesota.

COUPLE OF 60 YEARS, SEPARATED FOR 215 DAYS AMID PANDEMIC, REUNITES IN TOUCHING VIDEO: 'I MISSED YOU SO MUCH'

And from the first time they met in person, they began discovering things they have in common.

"We both keep things in order," Bazella said. "We have our lists and we like to get things done."
</item 41>

<item 42>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
The White Company is gearing up for Christmas with a range of new products that can give an extra cosy touch to your home or make affordable gifts to place
beneath the tree. From wreaths and garlands that beckon guests through the door, to warming scents that put everyone in the mood for Christmas, you will be
ready to welcome friends and family throughout the coming months.

The White Company is known for its carefully crafted products and an attention to detail that make it one of Britain’s most cherished lifestyle brands. Their
Christmas collection, available now, is full of festive products that not only make great presents, but can also help place your home at the centre of the
celebrations. Here we share some of The White Company’s festive suggestions and pick out a few of our favourite products from their extensive range

Make your home an open house

(The White Company)

Friends make the season much more enjoyable, so be sure to get your home ready so you can welcome them with warmth and friendship.
</item 42>

<item 43>
Dear Disney: If you want to last another century, lay off the legacy (Polygon, 2023-12-12T16:01:00+00:00)
But nostalgia-bait isn’t limited to Disney’s big birthday celebration: It’s basically what the company has been selling for decades now.

While living in and echoing its own past has been profitable for Disney, it isn’t sustainable. And ultimately, harping so hard on its own glory days is pretty
antithetical to Disney’s legacy. In order to move forward, it needs to shed the nostalgia — or at least not make it the company’s primary selling point.

Nostalgia is safe

From a moneymaking standpoint, it’s easy to see why Disney sticks to legacy-linked projects: They’re all but guaranteed to make bank. Disney’s live-action
remakes and sequels consistently get mixed to poor reviews, but they make hundreds of millions of dollars. People will pay to see their faves on screens again,
or to try to share their happy childhood memories with their own children.

At least, they will until they get tired of the diminished returns.
</item 43>

<item 44>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
MICHIGAN SIBLINGS REUNITE WITH THEIR 3-YEAR-OLD BROTHER AFTER HIS 6-MONTH HOSPITAL STAY FOR CANCER TREATMENT

"I was shocked and just so confused," Bazella said. "But at the same time, I wasn’t."

"When I met my mom, I truly felt unconditional love." — Diane Bazella

Over the next four years, Bazella reached out to people who were listed on her genealogy report, trying to figure out how they could be related, but with no
success.

Finally, one woman she contacted, who showed up as a close DNA match, emailed her back.

"She reached out and said, ‘I want to figure this out with you,’" Bazella said.

It took the two women more than a year to unravel the story.

"We were thinking [that] maybe I had a different birth father … and that maybe it was one of her relatives," Bazella said.
</item 44>

<item 45>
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
</item 45>

<item 46>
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
</item 46>

<item 47>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
For the occasion, everyone can bring a different type of wine – from red to white – and give a few sips from each bottle a shot. If you’re someone who’s a big
fan of wine, you could even end up discovering a brand that becomes your new favourite drink. When hosting the activity, you could make your own charcuterie
board – filled with different meats and cheeses – to pair with wine.

Playing a football game

If your friends have a fun, competitive side, you can take part in another outdoor activity. You and your friend group can host the event in any big outdoor
space you’d like, whether it’s a local park or your pal’s backyard.

In addition, football meets the typical theme of Thanksgiving, as a beloved tradition on the actual holiday is to watch a sports game with the family.

Hosting an early holiday gift exchange

Who’s to say that you can’t give your gifts to your friends a bit early this season?
</item 47>

<item 48>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
CLICK HERE TO GET THE FOX NEWS APP

So it's challenged me on that level.

But as it challenges me, it also allows me to go further in that relationship — and to deepen my prayer life.
</item 48>

<item 49>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Jada Pinkett Smith has revealed why she and her husband Will Smith never signed a prenuptial agreement before getting married.

The former talk show host, 52, spoke candidly about her husband during a recent interview with Parade. While discussing her new memoir, Worthy, Jada revealed
that she and Will didn’t sign a prenup when they were married in 1997 because they knew divorce wasn’t in the cards for them.
</item 49>

<item 50>
Power struggle in one of Canada’s wealthiest clans has sister accusing chairman brother of ‘vendetta’ (Fortune, 2023-10-12T22:22:46+00:00)
Loretta Rogers — the mother of Martha, Melinda, Edward and Lisa Rogers — died in June 2022. Alan Horn and Phil Lind, two longtime executives who were on the
Rogers board and aligned with Edward Rogers, died this year.

— With assistance by Kevin Orland
</item 50>

<item 51>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
McLean said, "I want to share something on this point. Jack Nicholson, who is a very smart man, said something very important here. He said, 'I don't think the
American public wants to be moved anymore.' He doesn't think people want to feel things. And I am here to tell you: They do feel things, but they don't have
anybody out there who's giving them anything to feel."

He went on, "It's all spectacle and empty. For example, we have a terribly, terribly empty political situation right now. I've never seen anything like it in my
life. Everywhere you look, there's an empty suit. Nobody's got any brains. They don't know how to use the English language — it's pathetic."

McLean said that "this is where music comes in. It can help you. It can help you feel better — but we have to get over things.
</item 51>

<item 52>
Power struggle in one of Canada’s wealthiest clans has sister accusing chairman brother of ‘vendetta’ (Fortune, 2023-10-12T22:22:46+00:00)
Still Excluded

Both Rogers-Hixon and Martha Rogers said in documents that they’re still being excluded from some parts of board and committee meetings and are being given
redacted board documents.

“I cannot properly perform my duties as a director if information that is provided to the rest of the directors is being withheld from me,” Rogers-Hixon said in
her affidavit. The two sisters are seeking a judge’s order to force the company to share information with them and allow them to attend, in full, all meetings
of the board, as well as board committees they belong to.

Rogers took “reasonable steps” to protect company information from a competitor, Schmidt said. Rogers-Hixon and Martha Rogers could have resolved the matter by
choosing a different lawyer, “and they chose not to do so,” she added.

The court filing also suggests that Rogers-Hixon was forced out of her role as a director of Maple Leaf Sports & Entertainment, the company that owns Toronto’s
professional hockey and basketball teams and in which Rogers Communications is a large minority investor.
</item 52>

<item 53>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
The Santa bribe turns the focus of Christmas into "selfish gain on the part of your children," Keeley added.

"Love your kids enough to learn how to manage their behavior appropriately and teach them self-discipline."

"It’s also lazy parenting, which never pays off in the long run," she said. "Being a mom is a professional career and deserves to be treated accordingly."

She added, "Love your kids enough to learn how to manage their behavior appropriately and teach them self-discipline."

3. Becoming a ‘holiday martyr’

It’s important to keep the holidays well-rounded, Keeley said.

5 HOLIDAY DECORATING MISTAKES THAT COULD REDUCE YOUR CHEER THIS YEAR

She called out "martyr moms" who are at their "peak performance" during Christmastime, putting everyone else before themselves.

"They wear themselves out making sure everyone else has the perfect Christmas, but never put themselves on the receiving end," she said.
</item 53>

<item 54>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 54>

<item 55>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Parenting no longer starts and stops with our children. Nor is it confined to those who have children. In a time of unrelenting change and ever-extending life,
most of us will – at some stage – find ourselves “parenting” our own parents.

Indeed, many of us – particularly those who had families later – will find ourselves simultaneously parenting our kids and our parents. In one breath we’ll be
begging our children to swap French fries for vegetables, and in the next breath we’ll be urging our parents to exchange cake for sardines. Little wonder
today’s midlifers are known as the sandwich generation.

The relentless pace of technology – accelerated by the Covid-19 pandemic – has made everything infinitely more complicated, leaving many older (and not-so-old)
people baffled and frustrated.
</item 55>

<item 56>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
8 authors and their 8 gift book picks for this holiday season TechCrunch talked to eight authors with ties to the startup community to see which books they
would gift this year

Book blurbs have become a central part of the publishing industry: Who better to endorse a book than other authors and thought leaders? In that same spirit, we
asked several writers to recommend books that you and other TechCrunch readers may want to gift this holiday season.

Read on for recommendations from:

The responses have been lightly edited for length and clarity. This article contains links to affiliate partners where available. When you buy through these
links, TechCrunch may earn an affiliate commission.

Jon Evans

You may know Jon Evans as a former TechCrunch columnist or from his engineering and CTO roles, but he is also a novelist. Most of his books are technothrillers
painting travelers caught in tricky situations in exotic locations.
</item 56>

<item 57>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
FIRST SUNDAY OF ADVENT IS A REMINDER TO ‘WATCH’ AND PREPARE FOR CHRIST'S SECOND COMING, SAYS FAITH LEADER

There are thousands of prayers on this app. And I'm instantly transported into a sacred space, no matter where I am.

No matter what, if you live in a major city or if you live in a place that's just really busy, you can pop on your headphones and connect to the app. You start
praying with a meditation and you're instantly just transported.

This is something that I've been so grateful for — and especially as we go into the hubbub and the busyness of the Christmas season, it's something that I'm
relying on daily, to be able to just cut through all that noise.

‘Transformative for people’

Question: Are people reaching out to you about your involvement with the app and asking you more about it?
</item 57>

<item 58>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
“Dairy, fish or non-processed meat can help maintain muscle strength and function, reducing the risk of frailty as we age.”

In truth, anyone over 50 would do well to follow these simple guidelines: engage with something new every day, take a daily walk of at least 20 minutes,
socialise regularly, take a daily multivitamin for seniors and check the protein content of our meals. Perhaps we should think of it as self-parenting.
</item 58>

<item 59>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
If you have a sober eye and look around at the entertainment landscape at other places that are able to celebrate improv and celebrate spontaneous comedy,
whether on Game Changer or Make Some Noise and things that push the envelope and play with the form — or even, one of my favorite things to do with Dimension 20
is taking improv comedians, who their entire creative life has been around following game, comedic beats, very in that UCB sketch structure, and let them open
their narrative wings and really dip into storytelling in a way they often don’t get an opportunity to do on stage. So on the one hand, yes, very much impostor
syndrome, and Oh, something that nice can’t be true. And then on the other hand, I do recognize the rare air we are breathing with having a space like this, so
that’s really wonderful.

I wasn’t completely certain that you’d slipped some stealth reveals into the announcement video, but I figured it was pretty likely. Which of them are you most
looking forward to?
</item 59>

<item 60>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
With this in mind, parents should avoid "processing their frustration around the holidays audibly around the children," she said.

"The ‘mom brain’ is wired to process problems rapidly and move on to solutions," she said. "The ‘child brain,’ however, is wired to process a problem internally
and take on the responsibility."

Said Keeley, "Knowing this, make sure you don’t do any ‘grinchy griping’ out loud to the children. You may see it as temporary venting, but they see it as, ‘Mom
is upset and I’m probably the reason.’"

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Instead, parents should stay calm, find a reason to be grateful and vocalize it, even when frustrations accumulate.

5. Neglecting the ‘give list’

While building a wish list is fun for kids, Keeley emphasized the moral importance of the "give list."
</item 60>

<item 61>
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
</item 61>

<item 62>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
“Listen, weddings are beautiful, but they can be very romanticised,” Jada said. “I feel that was a very real moment for the two of us to look each other in the
eyes, recognise that there would be tough times in this journey and to say to each other: ‘No matter what, we’re going to figure it out and that’s why we don’t
need a prenup, because I’m making a promise that divorce won’t be necessary, that we will figure this out.’”

The Girls Trip star explained how she and Will casually promised not to get a divorce, and how that decision impacted their perspective on on marriage.

“And we made that promise to each other without all of the bridal wedding beauty; it was just sitting on a log in his mother’s backyard, and going: ‘Hey’ -
having to really look at the possibility of us not being together,” she said.

This isn’t the first time that Jada has opened up about her long-term commitment to her husband.
</item 62>

<item 63>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
Going hiking

Depending on the weather outside, your plans for Friendsgiving could consist of going on a hike. Whether it’s at your local park or a trail that’s an hour or so
away from you, hiking is the perfect daytime activity for you and your friend group – no matter how big or small.

Decorating or baking sweets

(Getty Images)

Decorating or baking some sweet treats is another easy indoor activity. Whether you make a pie from scratch or simply frost your ready-bake sugar cookies, it’s
something interactive for you and your pals to do together.

You can also opt for treats that are on theme with the fall and winter seasons, from baking an apple crisp to decorating gingerbread cookies.

Running a Turkey trot

Whether it’s before, during, or after Thanksgiving Day, many cities in America host an annual Turkey Trot run.
</item 63>

<item 64>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
If you are looking for a budget template, Microsoft Office offers a holiday spending-focused version.

COMMUNICATE WITH YOUR LOVED ONES

If you’re experiencing a lot of financial pressure this holiday season, Alev recommends that you try to communicate your feelings to your loved ones.

“One of the hardest things is resentment can build up if you feel like you need to buy gifts for your family and you can barely make your student loan payments,
so bring things up,” Alev said.

Sharing your financial struggles can be hard. If you want to talk but don’t want to share every detail of your financial struggles, that’s okay. Ultimately,
what you want is for your loved ones to understand how you’re feeling.

Plauché just recently started sharing her money worries with her family.

“I have been open with my family, just that I’m not going to be able to give gifts that year,” she said.

EXPERIENCES VS.
</item 64>

<item 65>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
MEET THE AMERICAN WHO RODE WASHINGTON ACROSS THE DELAWARE ON CHRISTMAS, SAILOR-SOLDIER JOHN GLOVER

Each stanza of Longfellow's poem ends with "peace on Earth, good will to men."

Modern readers living in a post-women's rights world shouldn't take offense at the "good will to men."

The poem takes the reader on a journey from how the bells herald the mirth in the traditions surrounding Christmas.

One, it's referring to mankind — humanity — not specifically the male gender. And two, it's based on the King James translation of the Bible, of Luke 2:14:
"Glory to God in the highest, and on earth, peace, good will toward men."

The poem takes the reader on a journey from how the bells herald the mirth in the traditions surrounding Christmas: "Their old, familiar carols play/And wild
and sweet."
</item 65>

<item 66>
Author Melissa Lucashenko on playing with black and white binaries (The Age, 2023-10-06T04:50:00+00:00)
Eventually the family settled on Lucashenko’s ancestral land, Bundjalung, in the northern coastal area of NSW, ­buying a property and raising horses. But that
idyll ended in 2007, when Lucashenko and her husband divorced. She couldn’t afford to stay on the land and worried about becoming a “bag lady”. Around that
time, her 16-year-old daughter was hospitalised with mental health difficulties and the two of them moved back to Logan City, poor again. As she said in an
address at the 2013 Melbourne Writers’ Festival: “I knew what life was like in a suburb where the majority of people were ordinary, decent Australians, but a
significant minority were prepared to sell their children’s Ritalin in order to fund a heroin habit. Like some kind of weirdly reverse Charles Ryder coming upon
Brideshead, I’d been there before. I knew all about it.”

Advertisement
</item 66>

<item 67>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
And "I realized when I was young guy that I didn't want to be a poet. I didn't want to be an actor or a playwright or any of those things. I wanted to write
songs and sing songs. And so I think people cling to these things. That's why they're memorable. That's why they've lasted so long."

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

He added, "People go home to them. They're home."

McLean was recently inducted by the Nashville Convention & Visitors Corp. into the Music City Walk of Fame. Along with other artists, he was recognized for his
significant work in "preserving the musical heritage of Nashville and for contributing to the world through song," according to a media statement.

In receiving that honor, McLean was inducted by Connie Valens — sister of the late Ritchie Valens, whose death he immortalized in "American Pie."
</item 67>

<item 68>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade. Other Marvel characters have appeared on floats, but only
Spider-Man has been inflated to 80 feet and pulled through the Upper West Side. (That also makes him the only Marvel character to have his head horrifically
torn open by a tree branch.)

From his first comic book appearance, Spider-Man has been a reminder that life is hard and complicated, and being a superhero doesn’t preclude anyone from
experiencing ordinary frustrations, setbacks, and confusion. But no matter how Spider-Man’s Thanksgiving escapades turn out, they remind readers and viewers
that the holiday is about the hope of mutual connection, support, and nurturing. Even if the girl of your dreams is out of reach and the Green Goblin is on your
case, a table, some friends, and Aunt May’s rad turkey might just make everything better for a little while.
</item 68>

<item 69>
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
</item 69>

<item 70>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Give yourself an excuse to celebrate

(The White Company)

Christmas isn’t just about the Big Day, but finding an excuse to celebrate everything, from an impromptu evening of drinks or a family get-together playing
games. And as such celebrations are better with tasty treats to hand, The White Company has a range of homeware that makes sure you’re always ready for the
occasion whenever food or drink are called for. We love these Ferne Twisted Stem Champagne Coupes with their hand-twisted stems twinkling under the festive
lights and the hand-blown glass providing an extra touch of class to whatever sparkling drinks you serve in them.

For handing round the drinks, canapés or snacks to your guests we recommend this Barton Serving Tray. Its warm, silver-tone finish has wintery good looks,
setting off whatever you’re serving in style, while the high-quality aluminium, crafted in India, is durable enough to survive parties or energetic family play.
</item 70>

<item 71>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
EXPERIENCES VS. GIFTS

Another great way to save money is to skip material gifts and instead, grant your time. In many cases, your family would rather spend quality time with you.

Alev recommended planning low-cost activities such as a hike with your family, or attending a free event in your city. Other options can be a holiday movie
marathon with your friends, a free museum with your parents or a volunteering day with your family.

USE CREDIT RESPONSIBLY

Since Plauché is already paying her student loan debt every month, she is avoiding using her credit card this holiday season to avoid carrying more debt.

If using your credit card is your only option, it’s important that you use it wisely.

If you struggle with overspending during the holidays, Alev also recommends setting a budget for each of your credit cards.
</item 71>

<item 72>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
The couple has been honest about the trials and tribulations of raising their kids, especially to keep them grounded.

"It’s very important to me that they share a bedroom. I think their lives will be easier than most other people’s on the planet, and to develop a good
character, it’s important to always be going through something," Bell told Self in 2020.

"I like the fact that they will have to figure out how to share a bedroom, figure out how to share your closet, figure out how to share your space," she
continued. "If that’s the worst thing about your life, that you have to share a bedroom with your sister, you’re going to be OK."

CLICK HERE TO GET THE FOX NEWS APP

Bell also laid out her strict screen-time rules, but she admits they get a little lax on the weekends.

"They’re not allowed to play with our phones or have any screens really.
</item 72>

<item 73>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Michelle Andrews wears Friends With Frank “Marlowe” blazer, $549, and “Sabine” trousers, $399. Veja shoes, $240, from Hype DC. Credit: Hugh Stewart In many
ways, the relationship between Shameless Media and its audience is much like that between the friends. It began with a shared interest in celebrity gossip and
TV shows, before moving into more personal recommendations of books and podcasts, until eventually reaching the stage where life’s most personal questions can
be asked and answered. Ask Shameless, which lands in more than 64,000 subscriber inboxes each Friday, answers reader questions about work, dating, friendship
and more. The best of these advice columns have been published in a new book, 4am: Answers to the conundrums that keep you up at night. Andrews and McDonald’s
second book feels markedly different to their first, The Space Between.
</item 73>

<item 74>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
“I feel as though Will has a tremendous love and commitment to Jada, as well as to the marriage and the family unit,” she said. “The pride that he takes in
defending his wife is extraordinary, almost to the detriment of his image, at times.”

Ultimately, the public will never fully know what “heavy-duty work” Will and Jada are doing in their relationship, and according to Winter, it’s not necessarily
any of our business. Still, she believes that their choice to separate is something fluid and outside of the traditional marriage design - an evolving model
that could also come to serve other couples. If Will and Jada have been spending seven years apart as a married couple, why would they decide to go back to
living in the same household?

“They’re in the rough with a machete, carving a new path for themselves,” Winter said. “Why would they say: ‘Hey, let’s go back to the house and just relax?’
</item 74>

<item 75>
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
</item 75>

<item 76>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
Rachel has no interest in taking ayahuasca. But she is grateful her husband discovered it.

Advertisement

“After he did ayahuasca, he became like my dream husband,” Rachel says. “I was nervous about what it would do to him, but he came back a totally new man, so
appreciative of me and our family.”

Bills safety Jordan Poyer with his wife, Rachel, and their daughter, Aliyah. (Courtesy of Rachel Bush Poyer)

Highest-version Poyer made Poyer aware he was not doing the little things — waking up with a smile, giving Rachel a hug on his way out, or being present even
when his attention could be divided.

Poyer has turned off his DMs on Instagram and deleted his Twitter/X account. Instagram features a For You page — a personalized feed based on user engagement
patterns. In the past, Poyer’s was filled with posts of other girls, according to Rachel.
</item 76>

<item 77>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
The length of the race can vary, with options ranging from a 5K to a half marathon, so you and your pals can take your pick at what you’d prefer.

For example, in New York City this year, one Turkey Trot is being held at the Flushing Meadows-Corona Park. During the race, which takes place on 25 November,
participants will be running for the Rolling Thunder organsiation, which is a non-profit “for mainstream athletes who are developmentally disabled or have other
special needs”.

At-home wine tasting

Typically, a night out at the bars with your friends can get a bit expensive, depending on which spots you go to. In a similar vein, a trip to a winery can rack
up a hefty bill, and it’s not the most enjoyable activity when it’s cold outside. With that in mind, your Friendsgiving plans could consist of hhosting your own
at-home wine tasting.
</item 77>

<item 78>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Credit: Binge My top Binge recommendation is Strife (December 6). It’s not a direct adaptation, but this new Australian comic-drama about a woman trying to keep
up with her own life is based on Mia Freedman’s 2017 memoir, Work Strife Balance. Asher Keddie, who has previously summed up the conflicting demands on
professional women in Offspring and Paper Giants: The Birth of Cleo, plays the fictional Evelyn Jones, a blogger who strikes a chord and becomes an online
publisher and media commentator just as her marriage is coming apart. Evelyn keeps getting pulled in every direction, a situation that should be both comically
rich and smartly telling in the hands of the show’s creator, Sarah Scheller, who previously put together the terrific motherhood comedy The Letdown (currently
on Netflix). The supporting cast includes Matt Day (Rake) and Jonathan LaPaglia (The Slap).
</item 78>

<item 79>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Black Friday and Cyber Monday may be in the past, but some sales are still hanging around (although maybe not for long). For more leftover deals we recommend
across all categories, be sure to check out the rest of the Cyber Monday still available here.

Every month or so, we like to ask our staff about their favorite stuff — whether it’s pet toys, travel aids, kitchen gadgets, or straightforward tech. And the
results are usually very different, very interesting, and a lot of fun.

In celebration of the annual post-Thanksgiving sales, we looked through some of our recent “favorites” articles and found deals on a lot of the tech, kitchen
tools, travel aids, and pet toys we like. We thought we’d list a few in case you’ve read about them in the past and thought, “Well, that sort of sounds good,
but it’s a bit pricey.”
</item 79>

<item 80>
Every movie and show coming to Netflix in November (Polygon, 2023-11-01T12:00:00+00:00)
It’s a one-night event to honor artists who defined comedy and culture for decades... all while standing in front of a simple brick wall.

Available Nov. 8

The Billionaire, the Butler and the Boyfriend (Netflix Documentary)

From Netflix: How did a conflict between the world’s wealthiest woman and her daughter spiral into national scandal? This riveting docuseries tells the whole
story.

The Claus Family 3 (Netflix Film)

When the delivery of presents goes wrong and Grandpa Noël gets in trouble, siblings Jules From Netflix: and Noor must work together to save Christmas. Can they
do it?

Cyberbunker: The Criminal Underworld (Netflix Documentary)

From Netflix: This documentary reveals how a group of hackers powered the darkest corners of the internet from a Cold War-era bunker in a quiet German tourist
town.

Escaping Twin Flames (Netflix Documentary)

From Netflix: In our digital era, why not turn to the internet to find your soulmate?
</item 80>

<item 81>
A timeline of Will Smith and Jada Pinkett Smith’s relationship amid separation (The Independent - Life and Style, 2023-10-12T18:10:45+00:00)
Less than two weeks later, Jada and Will appeared on an episode of Jada’s Red Table Talk where Jada confirmed that she did have a relationship with Alsina,
saying that she and Will were separated at the time.

“We decided that we were going to separate for a period of time and you go figure out how to make yourself happy and I’ll figure out how to make myself happy,”
Jada said at the time.

“From there, as time went on, I got into a different kind of entanglement with August... Yes, it was a relationship absolutely.”

Jada also said that Will didn’t give permission, as the only person who could give her permission was herself.

2021: Jada discusses her and Will’s sex life, Will’s memoir is released

In another episode of Red Table Talk in October 2021, Jada said it “takes work” to maintain a spark in the bedroom.

“It’s hard... the thing Will and I talk about a lot is the journey.
</item 81>

<item 82>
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
</item 82>

<item 83>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
But the amount of time they’ve spent separated begs questions about all long-term relationships in general. When is it the time for couples to throw the towel
in? And when should separations ultimately become the end result that couples have tried to avoid: divorce.

While there’s never a simple answer to the question, relationship experts have discovered the signs that it’s time to keep fighting for the one you love, or
time to let them go.

Speaking to The Independent, New York City-based relationship expert Susan Winter highlighted the jarring differences between a separation and divorce. When it
comes to divorce, Hollywood couples can notably get involved in lengthy legal processes, from dividing financial assets to creating child custody agreements.
Although we don’t know the terms of Jada and Will’s separation, Winter believes that they’re showcasing a non-conventional relationship that’s not familiar to
the public. Will and Jada’s dynamic includes living in separate homes, but it could be a choice that’s for the better.
</item 83>

<item 84>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

American farmers grow twice as many cranberries as No. 2 Canada and about 20 times the production of third-place Chile, according to data from the Cranberry
Institute in Carver, Massachusetts, next to Plymouth.

The state of Wisconsin, meanwhile, surpassed Massachusetts decades ago as the nation’s top cranberry grower.

Six out of 10 Americans say that cranberry sauce has and always will be on their Thanksgiving table, while more than one third say they "can’t live without"
cranberry sauce on Thanksgiving, according to Ocean Spray.

Cranberry bogs remain a signature of the landscape in the land of the Pilgrims.

"I felt I could do something for New England. You know, everything in life is what you do for others." — Marcus Urann

"For Massachusetts and for this region, they’re so much a part of our history and our culture," said Wick.
</item 84>

<item 85>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
But he found himself daydreaming of a simpler life, where he could keep bees, grow vegetables and press cider to drink on a Friday night and live closer to the
land.

Visiting the Possibility Alliance, a sprawling 11-acre homestead filled with fruit trees, goats, chickens and a garden, allowed him to scratch an itch he’d
entertained for much of his adult life.

The Hughes family, which operates the homestead, and its guests live largely without electricity or modern technology.

The family of four doesn’t fly because of climate concerns and also doesn't own a car. Their main use of fossil fuels is to take passenger trains to climate
protests.

They try to eschew capitalism and have built, instead, a "gift economy" where resources are shared and skills are traded among neighbors in this tiny corner of
Maine. They grow much of their own food, hold trainings for climate protesters and plan to host refugees as climate disasters worsen.

Nights are illuminated by candlelight. Neighbors drop by without notice.

“We’ve created what existed 100 years ago,” Ethan Hughes said.
</item 85>

<item 86>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
"They’ve been part of a fabric of our region from Indigenous people until today."

Urann saw what cranberries could be far beyond the land of the Pilgrims.

"I felt I could do something for New England," Urann told the Associated Press in a story that ran around the nation on Thanksgiving in 1959.

CLICK HERE TO GET THE FOX NEWS APP

"You know, everything in life is what you do for others."

To read more stories in this unique "Meet the American Who…" series from Fox News Digital, click here .
</item 86>

<item 87>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Don’t get me wrong. I love staring at my dog, but she doesn’t get the enrichment she deserves when her activity levels are tied directly to my ability to give
her undivided attention. That is, until I bought the Pet Fit For Life Plush Wand. It has a toy attached to a long chewable rope that is suspended from a metal
pole. Now, I not only toss the toy about the room from the comfort of my couch but also Trudee is so distracted by chasing it that she doesn’t notice if I am
not making direct eye contact. It’s a win-win.

Verge Deals / Sign up for Verge Deals to get deals on products we've tested sent to your inbox daily. Email (required) Sign up By submitting your email, you
agree to our Terms and Privacy Notice . This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 87>

<item 88>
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
</item 88>

<item 89>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
To help keep their kids grounded, Kunis revealed in a 2020 interview on "The Late Show with Stephen Colbert" how she keeps their privilege in check.

"I like to remind them that Mommy and Daddy have money, but they’re broke all the time," she said with a laugh. "That is not their bedroom, it is my bedroom
that I’m letting them use, so they better take good care of it."

She continued, "I say this in jest, but really they don’t have things … they’re raised on hand-me-downs from girlfriends’ kids’ clothing; we garden."

Kunis noted her kids are lucky to be born into a famous family and wants to ensure they are grateful.

"Our kids are super-fortunate," she said. "Regardless, they were born at the right time to the right people, and I love them, but they’re not going to be
entitled a--holes."
</item 89>

<item 90>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
inflated Getty Macy's Thanksgiving Day Parade takes place in New York Sinclair's DINO balloon flies as the parade passes down 6th Avenue Reuters Macy's
Thanksgiving Day Parade takes place in New York An NYPD officer stands by AP Macy's Thanksgiving Day Parade takes place in New York The Charlie Brown balloon
flies in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York A marching band takes part in the parade Reuters Macy's Thanksgiving Day
Parade takes place in New York A balloon flies in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York A performer in the parade AP Macy's
Thanksgiving Day Parade takes place in New York The Ronald McDonald balloon flies in the parade AP Macy's Thanksgiving Day Parade takes place in New York A
clown performs in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York The Olaf balloon is inflated Getty Macy's Thanksgiving Day Parade
takes place in New York Flag wavers take part in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York Clowns on roller blades perform in
the parade Reuters Macy's Thanksgiving Day Parade takes place in New York The Charlie Brown balloon is
</item 90>

<item 91>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Michelle Andrews (right) wears Venroy shirt, $280, and pants, $280. Credit: Hugh Stewart

Advertisement

Only five per cent of the letters submitted to the Ask Shameless inbox are published. But after reading hundreds of requests for advice in the past three years,
Andrews and McDonald are in touch with the most prevalent issues plaguing women today. One of those, says Andrews, is that “a lot of young women do not receive
the basic level of affection, attention or love from their male partners”. While there are questions the pair don’t feel qualified to answer yet – such as when
to have kids – there’s also a kind of magic in the fact that Shameless listeners have access to McDonald and Andrews while they’re still in the thick of these
struggles themselves. Loading Building a brand on trust is both a big achievement and a risk. How worried are they about getting it wrong? Turns out, not very.
</item 91>

<item 92>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
To the extent that past is prologue, I found it very compelling for framing my expectations for what’s to come with the newest and most shocking forms of mass
data collection and use.

Jerry Neumann

“Founder vs Investor,” a recently published non-fiction book, crosses two perspectives on venture-backed startups; entrepreneur Elizabeth Zalman is the founder,
and veteran VC Jerry Neumann is the investor. Together, they share insights on how both sides can best work with one another.

Book recommendation: “How Data Happened: A History from the Age of Reason to the Age of Algorithms,” by Chris Wiggins and Matthew L. Jones

Ten years ago data was “the new oil”. Now it’s something more… read the tech news and you have to wonder if anything else even matters. As a humanist, I hope
so, but I don’t think you can reason about that unless you know the history. “How Data Happened” is that history. Wiggins and Jones cover the idea of data from
the advent of statistics through today.
</item 92>

<item 93>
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
</item 93>

<item 94>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
When it comes to introducing your partner to your family, there’s still some extra planning to be done ahead of time. If you’re travelling this month, you may
need to decide on sleeping arrangements - as opposed to residing in your parent’s house - in order to minimise family stress.

“It would be really helpful to have conversations beforehand, so it’s clear what you are agreeing or not agreeing to,” Lurie explained. “For example, if your
family isn’t comfortable with you bringing someone home and sleeping in the same bedroom, then you and your partner may stay elsewhere. But those would be
conversations that you all need to have together. It really depends on your relationship with your family and with your partner.”

It’s also important to be checking in with your partner while spending time with your family. These check-ins may include some quality time together, so that
any family drama that may arise isn’t hurting your relationship.

“I’d recommend pulling your partner aside and saying: ‘How are we doing?’
</item 94>

<item 95>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It was still worth it, though.)

Fuzzy cat bed

Elizabeth Lopatto, senior reporter

Jeeves loves to be in the office with me while I work. (I assume she’s supervising.) Anyway, to make her cozier, I got her this fuzzy cat bed. At first, she was
afraid of it — she’s extremely shy around new people and objects — but now, a year later, it’s her favorite place to sit that isn’t my lap. Usually, she spends
the afternoon snuggled up in it.

Distracting dog toy

Kaitlin Hatton, audience manager

Trudee, otherwise known as My Boss, is notoriously insistent on being the focus of my attention. At any given moment, she has 20 toys strewn about my apartment,
but she will not play with them unless I’m watching her — like literally, no distractions, sitting within feet of her, just staring at her chew on her toys for
hours on end.

Don’t get me wrong.
</item 95>

<item 96>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
In addition, vendors are also selling a range of goodies – from ornaments to jewellery to scarves – which is the perfect chance to do some early holiday
shopping.

Hosting a movie marathon

Instead of hosting a big dinner, you could opt for another budget-friendly activity at your home: hosting a movie marathon. With the help of your friends, you
can make a list of any horror, romance, or comedy movies that you want to watch for the day. You could also top off the activity off by supplying an assortment
of snacks for your pals, or by cooking a meal all together.

Your movie options can also match the theme of Thanksgiving, with films like A Beautiful Day in the Neighborhood (2019), Toy Story (1995), Addams Family Values
(1993) and A Charlie Brown Thanksgiving (1973). If you want, you could add some Christmas movies to the mix, including Elf (2003), It’s A Wonderful Life (1947)
and Steel Magnolias (1989).
</item 96>

<item 97>
Jonathan Roumie on faith and prayer life during Advent and always: 'God hasn't forsaken us' (FOX News - Lifestyle, 2023-12-05T09:00:54+00:00)
HALLOW APP ANNOUNCES COLLABORATION WITH LIAM NEESON FOR NEW ADVENT SERIES THIS YEAR

People can "disconnect from the chaos of the real world, the divisiveness, the anxiety" that exists, said Roumie, by connecting with Jesus through prayer.

They can find "peace and a deeper relationship with Christ, and I think that's really the goal of the prayer challenge," he said.

Roumie said that building a habit of prayer "is easier than people think."

He added, "As you consistently tap into that habit, you find your relationship with Jesus growing deeper and deeper, just automatically. And as a result, you
then experience much more peace, tranquility and serenity in your life and the ability to really muscle through some of the most difficult obstacles and
challenges that life can throw at you," he said.
</item 97>

<item 98>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
“The amount of media and content that we consume, political and cultural, where people get their information … It’s getting more and more intertwined,” Henry
said. “To be effective ideologically, when it comes to campaigns and these wins that we want, we have to understand how these ecosystems work, and be
strategically using them or else we risk being left behind.”

Engaging with voters online requires more than just working with popular creators. In Ramaswamy’s case, an endorsement from Jake Paul only drove animosity from
TikTok viewers. While his older brother, Logan Paul, has made the occasional social commentary on his podcast, the younger Paul has rarely engaged with politics
or social issues. Jake Paul is generally disliked online for the running list of allegations against him, including sexual assault accusations.

The Paul brothers have a reputation of promoting anyone and anything for a paycheck, and when Jake Paul posted a political endorsement out of the blue, viewers
immediately questioned how much Ramaswamy paid him.
</item 98>

<item 99>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
"We have our lists and we like to get things done."

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

"I also remember the first time we met — ee were getting ready to go out and she dug in her purse and pulled out all these tubes of lipstick. I said, ‘Oh my
God. You've surpassed me.’ We both constantly put on lipstick. It's so funny."

Bazella continued, "We both like [garden] gnomes and we’re kind of collecting them now. Our mannerisms are similar. We have the same sense of humor."

"One of the main dreams is that we stay healthy and I live long enough … so we can make up some of this time." — Sherri Geerts

Bazella said she has met all four of her siblings — and also has formed a relationship with her birth father, Victor Rebeck, 84.
</item 99>

<item 100>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
On Twitch, debate streams between creators across the political spectrum are wildly popular, and between May 2021 and May 2022, the site’s Politics tag tripled
in viewership. The platform itself is a haven for some figures on the far-right who have since been kicked off of YouTube.

Republican politicians, however, have failed to establish the rapport with young voters that their Democratic counterparts have. While X, the site previously
known as Twitter, has become a conservative incubator, Republican politicians haven’t taken advantage of the platform the way far-right influencers have.

That gap in digital fluency is most apparent in the way politicians approach new platforms. In 2020, Ocasio-Cortez encouraged viewers to vote in the upcoming
presidential election by inviting the most popular streamers to play the pandemic’s most popular game on her newly launched Twitch channel.
</item 100>

<item 101>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
Speaking of the Christmas season, McLean — born in New Rochelle, New York — said that "the holidays are a time for families to come together. I remember as a
kid sitting around the record player and listening to music with my family. We all had our favorites, which we played over and over again."

DON MCLEAN OF ‘AMERICAN PIE’ FAME TELLS FOX NEWS DIGITAL, ‘I DID THE RIGHT THING WITH MY LIFE’

He said that "all the greats from Bing Crosby to Gene Autry influenced me — so I've included my version of their classics on ‘Christmas Memories: Remixed &
Remastered.'"

McLean is working all the time, he told Fox News Digital.

"American Boys," another new album of his, is coming out in February 2024 — and he's getting ready to tour again in the U.S.

His touring schedule in the year ahead may take him to the Far East, he suggested.
</item 101>

<item 102>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
After her recovery, the "El Shaddai" crooner shared the stage with her husband Gill during the Christmas season for several performances. Grant and Gill have
been married for 23 years.

CHRIS STAPLETON EXPLAINS HOW HE AND WIFE KEEP ROMANCE ALIVE, ‘OVERCOME OBSTACLES’ TOGETHER

Chris Stapleton and Morgane Stapleton

Chris Stapleton revealed a few tips about his marriage to his wife of 16 years, Morgane Stapleton.

"The key to a successful marriage, I’d say communication," Stapleton, 45, told Fox News Digital at the 2023 Rock & Roll Hall of Fame induction ceremony.

"We’re always working on that… love and kindness and patience. I think you have those things in play, hopefully, you can overcome whatever obstacles."
</item 102>

<item 103>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
What were the hurdles we don’t hear about because getting dumped by your parent company and the onset of the COVID-19 pandemic overshadow them?

Mulligan: Susana, every day I awaken and am hurled Wallace and Gromit-style out of my bed into another day of making content and telling stories and doing the
stuff we get to do at Dropout. Being asked what our strategy was — I think Sam is much better, writ large, at top-down, bird’s-eye strategic oversight than I
am.

Reich: Zooming out is what you’re saying, I’m good at zooming out?

Mulligan: You’re great at zooming out. Asking me what our strategy was is sort of like — Susana, you’ve pulled up alongside a man sprinting from a bear, and are
like, What was the thought process behind going left at that tree back there? And I’m like [unintelligible gasps]. That’s the headspace that I operate from.
</item 103>

<item 104>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Being social, says Laird, is as important as trying new things: “Research shows that those who are more social are also more resilient to chronic conditions and
often have a stronger immune system.”

Anyone with older parents should be urging them out for a walk five days a week Dr Eamon Laird, health and ageing researcher

Depression among the elderly is on the rise and often goes unnoticed. Gerontologists now believe that it is one of the most common psychiatric disorders among
the elderly – with half of all cases going undiagnosed. When elderly parents become depressed (many of them come from a generation not accustomed to talking
about their mental health), it can be difficult to know how to respond. But Laird’s latest report suggests that a daily walk could help. His study of more than
4,000 older adults found that as little as 20 minutes of daily walking could cut the risk of depression by up to 43%.
</item 104>

<item 105>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
You know, I guess there’s adult literature that’s as haunting as Watership Down, but something about the juxtaposition of the cute little bunnies, and a story
about death, displacement, horror... Lovecraft wishes that he could have the eldritch horror of rabbits trying to describe a road and the cars that drive on it.

Sam Reich: We want to take our audience and expose them to deep trauma. [laughs] And the way that you do that is by luring them into a sense of comfort and
security.

Mulligan: The mental mathematics of the season are also a fun thing. The fact that we go like, Hey, it’s tough being a little furry critter, the woods are
dangerous. You know, we see nature documentaries where little stoats and bunnies are getting absolutely eviscerated by falcons and stuff, and you watch it and
you’re like, Tough break, buddy, and you move on with your day. But we’ve given them names and voices.
</item 105>

<item 106>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
Between being a mom and a new grad with a salary to match, Plauché says she can barely manage her daily expenses. Still, she feels a responsibility to give her
family gifts because that’s how they have traditionally shown each other love.

“I don’t want to give my family this message that they’re not loved and it definitely adds a lot of pressure,” she said.

Johnson feels guilty because the holidays are the time she feels she can show her family how grateful she is for them. She has always prided herself on being a
great gift giver who not only finds something nice but knows how to spot unique and special gifts.

“I think I’m a little embarrassed to tell them that this year I might not be able to be a good gift giver,” said Johnson.

Acknowledging that you’re feeling pressure is a good first step towards making a plan to set expectations and be realistic about what you can spend.
</item 106>

<item 107>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The spotted white beagle and his adolescent cohort – Charlie Brown, Marcie, Peppermint Patty, and many more – have always transferred easily from a panel on the
page to an animation frame, and this official adaptation has a trademark mix of wry humour, flights of fantasy, and heartwarming camaraderie. Happiness is
Holiday Traditions is a bonus special to close off the third season of the series, and it will stay true to the rule that helps make Peanuts endure: no adults
are seen or heard. Also on Apple TV+: The trailer for Family Plan (December 15), an action-comedy feature where Mark Wahlberg plays a former master assassin who
left the trade and secretly built a new life in the American suburbs as a cheerful husband and father, is goofy as all heck. The question is whether it’s
ludicrous fun or just sappy shenanigans?
</item 107>

<item 108>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
MILA KUNIS AND ASHTON KUTCHER LAUGH OFF CRITICISM RECEIVED FOR THEIR BATHING ROUTINE CONFESSION

Candace Cameron Bure

"Full House" star Candace Cameron Bure is a proud mom of three with husband Valeri Bure: Natasha, Lev and Maksim, who are now all in their early 20s.

When her kids were teenagers, Bure spoke with L.A. Parent about her parenting style, noting that she can be "strict."

"I hope my kids would say that I’m a loving mom," Bure said. "They would also describe me as strict. We set firm boundaries, but there is always love and
grace."

She continued, "I’m the mom that needs to meet the parents before my kids can go to a new friend’s house. I want to know who they’re with, where they’re going.
</item 108>

<item 109>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

As Thanksgiving fast approaches, Americans are in the midst of writing their menus and buying the ingredients for their lavish feasts. And although it’s a day
filled with food and family, there is another popular tradition that’s held around the holiday: Friendsgiving.

Every year, Thanksgiving is celebrated on the fourth Thursday of the month, with the holiday falling on 23 November this year.
</item 109>

<item 110>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Speaking to the crowd, Will said that Jada’s positive relationship with Zampino allowed all three of his children the chance to grow up together.

“Can you show up and love somebody for the rest of your life, even when you don’t agree with them?” he asked. “Jada is the best friend I have ever had on this
planet and I am going to show up for her and support her for the rest of my life.”

This isn’t the first time that Will has opened up about his relationship, as it’s continued to make headlines. Earlier this week, he appeared to mock the
publicity storm surrounding him and Jada in a video titled “Official statement” shared on Instagram. “So, here’s the thing. My opinion is... uh…” the actor
said, before sneezing into the crook of his arm. As he sneezed, the video comically zoomed out to show several different landscapes including lakes and
mountains.
</item 110>

<item 111>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
"Many parents make the mistake of teaching their children that Christmas is a time to make a ‘wish list’ and get what they want," she said.

"Many parents make the mistake of teaching their children that Christmas is a time to make a ‘wish list’ and get what they want."

"This is loads of fun, but can often create a big case of 'the gimmes’ in your children."

She added, "Life is balance. It’s about receiving and giving."

As parents guide their kids to create a wish list, Keeley encouraged them to spend equal time creating a list of gifts to give to family and friends.

"Collaborate with them on what they want to give to the people they love, and encourage them to use their imagination and creative ability, not just your credit
card," she said.
</item 111>

<item 112>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Perhaps one of the reasons why Jada and Will have promised not to get a divorce is because they also agreed not to sign a prenuptial agreement. In an interview
with Parade published on 13 October, Jada explained it was her special connection with Will that encouraged them not to sign a prenup before getting married.

“I feel that was a very real moment for the two of us to look each other in the eyes, recognise that there would be tough times in this journey and to say to
each other: ‘No matter what, we’re going to figure it out and that’s why we don’t need a prenup, because I’m making a promise that divorce won’t be necessary,
that we will figure this out,’” she recalled. “And we made that promise to each other without all of the bridal wedding beauty; it was just sitting on a log in
his mother’s backyard, and going: ‘Hey’ - having to really look at the possibility of us not being together.”
</item 112>

<item 113>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

Don McLean, the iconic artist and musician behind the mega-hit "American Pie" and other well-known hit songs, has just released a new album of classic Christmas
tunes — and shared a personal connection to one of the songs with Fox News Digital in an exclusive phone interview this week.

He said "Silent Night," which he performs on the album, "was my mother's favorite song that I used to sing at Christmastime for her."

He added, "It's powerful. It's a powerful song."
</item 113>

<item 114>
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
</item 114>

<item 115>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
While the winter holidays are still weeks away, you could use your Friendsgiving to host your annual gift exchanges.

For example, many friend groups in the US have opted for the budget-friendly activity of Secret Santa, where each person is randomly assigned someone to give a
gift to. During the exchange, you then reveal to your pal that you’re their “secret Santa,” before giving them their present.
</item 115>

<item 116>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
His touring schedule in the year ahead may take him to the Far East, he suggested.

"As you may have remembered, the president of South Korea [Yoon Suk Yeol] sang ‘American Pie’ to our president in the White House this year — it was a big
story, and he got a guitar signed by me," McLean said of the state dinner event held by the Biden White House on April 26.

McLean's recent tours over the past two years have celebrated the now 50-plus anniversary of "American Pie," the 8½-minute folk-rock ballad and cultural
touchstone about the loss of innocence among the early rock ‘n’ roll generation.

Music "can help you. It can help you feel better — but we have to get over things. We have to get over stuff." — Don McLean to Fox News Digital

After spending eight weeks on the charts, the song hit No. 1 on the Billboard chart on Jan.
</item 116>

<item 117>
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
</item 117>

<item 118>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 118>

<item 119>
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
</item 119>

<item 120>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

"The thing about metastatic breast cancer is it seems to really take so many powerful and amazing young women," Scalera said.

"Rebecca was certainly a rock star," Scalera added. "Everything was possible with her. There were no limitations on what she could accomplish in life. She was
the perfect kind of person to convert her challenge with metastatic breast cancer into a foundation that is really focused on making a change for others."

And the Mombies, Scalera said, are focused on fun.

"It's all that Rebecca ever wanted for this foundation," Scalera said. "The Mombies are the perfect personification of that."

CLICK HERE TO GET THE FOX NEWS APP

That’s what keeps Garin and her friends dancing for donations.

"That's the most important thing to me, that we are doing this for a cause," Garin said.

"It’s not just for the kids to see us dance," she added.
</item 120>

<item 121>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feeding friends and family is perhaps one of the most humane acts we can pursue. It’s less about the spirit of giving, and more about admitting that people
have innate, basic needs, like food and social comfort, and that those needs are best fulfilled when people work in tandem. Honestly, we should try to do it
more on every other day of the year: The number of people volunteering to help feed the homeless and families in need peaks around November and December, but
that energy needs to be carried through the preceding 10 months, too.

Spider-Man represents these needs, even though very few of us have to balance photojournalist work, a fraught dating life, and pummeling Dr. Octopus. Peter
Parker is often the most financially strapped among his Avengers buddies, and frequently the loneliest, too. Those are recognizable traits among many young
people, even those without radioactive-spider powers. When you’re growing up and trying to figure out the world, it’s easy to feel lost and isolated.
</item 121>

<item 122>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
And despite his continued drinking, he made steady progress in his early NFL years.

GO DEEPER Graham: Bills rally around Sean McDermott in another win over Chiefs

In his third season, when he was an emerging starter with the Cleveland Browns, he DM’d an Instagram model after she liked one of his posts on Twitter. She was
a freshman at Florida Atlantic, a small-town girl from the Adirondacks who knew nothing about football but thought Poyer was cute. He traveled to Florida to
meet her, and before the weekend was over, Poyer declared, “I’m going to marry this girl.”

Advertisement

Poyer made numerous trips to Florida that offseason. That spring as Rachel Bush was finishing her freshman year of college, she learned she was pregnant. After
their daughter, Aliyah, was born, Poyer signed with the Bills, and the family moved to Buffalo. He and Rachel married in 2018.

His drinking was out of control by then.
</item 122>

<item 123>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
"It’s a story with a good ending," Geerts told Fox News Digital.

For Bazella, it appeared the search for her birth parents would not be an ordinary one — but rather an epic journey with numerous twists and turns.

TEXAS SIBLINGS REUNITE IN EMOTIONAL VIDEO AFTER BROTHER SAVES 2-YEAR-OLD SISTER FROM DROWNING

The process took grit and determination, research and genealogical skills and most of all, a deep-rooted desire to find out where she belonged, Bazella said.

‘Spent a lot of time’

Bazella first found Geerts, her birth mother, in May 2021, and they met in person in 2022.

But it was only recently that she actually found the courage to share the story of her decades-long search, she said.

"I’ve spent a lot of time dealing with the healing part of it," Bazella said.
</item 123>

<item 124>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“I think anytime that emotions are heightened, with the holidays certainly being one of those times, our expectations are really high,” she said. “We’re
expecting it to be this joyful, happy, perfect occasion. So, we sometimes forget that the holidays come with a lot of stress.”

Despite tensions between relatives at the dinner table, that doesn’t mean your relationship shouldn’t be celebrated. Saba Lurie is a licensed marriage and
family therapist at Take Root Thereapy in California. She explained to The Independent that while there isn’t a right or wrong time to introduce your partner to
your family, the intentions of such an introduction must be clear. Not only should you have already discussed where your relationship is headed, but you should
also tell your partner everything they need to know about your family.

“I think you should tell the person why you’re bringing them home for the holidays, so you’re on the same page about the intentions and what’s motivating the
decision to include,” she said.
</item 124>

<item 125>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Epoch Times representatives also deny an affiliation with Falun Gong, despite the two groups’ clear financial and organizational ties: The Epoch Times board
members and most staff are Falun Gong practitioners. The nonprofits behind The Epoch Times and Friends of Falun Gong, the movement’s advocacy organization,
share executives and provide grants and services to each other, according to tax filings. And the newspaper, along with a digital production company and the
heavily advertised dance troupe Shen Yun, make up a nonprofit network that the leader of the religious movement calls “our media.”

Li Hongzhi during an interview in New York in 1999. Henny Ray Abrams / AFP via Getty Images

In 2009, Li Hongzhi came to speak to his followers, volunteers who worked at The Epoch Times’ offices in Manhattan. Li’s instructions for the group were simple.
They needed to reach people outside of the Falun Gong religious community. And they needed to make money. A lot of it.
</item 125>

<item 126>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Americans started preparing their Thanksgiving menus weeks ago, with the requisite turkeys and stuffing ingredients likely already purchased for the holiday,
which is celebrated this year on Thursday 23 November.

Apart from the food - arguably the main component of the day - the holiday is a beloved time of year when Americans come together to celebrate what they are
thankful for, either with family or friends.

In America, Thanksgiving is a cultural holiday that symbolises peace, thankfulness, and the beginning of the holiday season.

What is Thanksgiving and where did it come from?
</item 126>

<item 127>
Travis Kelce faces backlash after comments about ‘finding a breeder’ resurface amid Taylor Swift romance (The Independent - Life and Style,
2023-10-30T20:56:51+00:00)
In the episode of his podcast, the Philadelphia Eagles star asked his mother, Donna, which of her two sons she was “rooting for,” as the Eagles and Chiefs were
preparing to play against each other in the Super Bowl at the time.

“You’ve said in the past to both of us that you root for me because I’ve given you grandkids,” Jason, who shares three children – Wyatt, four, Elliotte, two,
and Bennett, seven months – with wife Kylie Kelce, said. “I’ve always known that you root for Travis. So who do you actually root for?”

After Jason asked his mother again who she was rooting for, “if in a battle to the death,” Donna responded by asking who he’d pick to save if she and her
husband, Ed Kelce, were stranded in the middle of the ocean.
</item 127>

<item 128>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
One of our great misfortunes today comes from not letting the carols of Christmas take their rightful place of importance.

Advertisers use them to sell products and so we miss their true meaning. A phone company's radio ad uses "Joy to the World" to hype a new phone plan.

AT CHRISTMAS, DON MCLEAN SINGS THE PRAISES OF ‘SILENT NIGHT,' OTHER HOLIDAY CLASSICS: ‘MY MOTHER’S FAVORITE'

Instead of "The Lord is come, let heaven and earth rejoice" — we now hear how much better one company's wireless plan is over another.

How can a hurting world know joy's powerful message of hope for a darkened world when marketing takes precedence over the words, "He rules the world with truth
and grace, No more let sin and sorrow grow ... He comes to make His blessings flow, far as the curse is found."

The most popular Christmas carol used in marketing ads is "Carol of the Bells."
</item 128>

<item 129>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
“We love our family and we love each other. It’s more of a life partnership," Jada explained. "Now, 10 years from now, Hoda, who knows?”

During a 2018 episode of her Facebook Watch series, Red Table Talk, Jada doubled down on her stance about divorce, as she recalled the the hard conversation she
had with Will about the topic before they got married.

(Getty Images)

“I told Will from the gate, I said let me tell you something: ‘If you marry me, know this: we’re gonna be together. We’re going to be under the same roof,’” she
said. “For me personally, I’m not mature enough to have a divorce, I’m just not. I don’t think I would ever be mature enough, I don’t.”
</item 129>

<item 130>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Elizabeth comes with an open mind, ready to inhabit Gracie and fully understand her. And yet, across Todd Haynes’ May December, we see how nothing is as simple
as Elizabeth — or the audience — thinks. Gracie is always more than meets the eye: more emotional, more aware, more monstrous. And throughout the movie, Haynes
expertly teases out the two women’s mysteries as they each try to craft an identity around the other.

Haynes’ film certainly has callbacks to other, classic movies about selfhood. But in a way, May December feels most in line with something like The Rehearsal,
which also has a lot on its mind about how blurry the line between real life and performance can be, and particularly how traumatic it is to ask kids to behave
like adults. It’s something Melton’s Joe is tragically caught in the middle of, and something May December always has on its mind, even when it feels like it’s
about other things.
</item 130>

<item 131>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
1 SPOT FOR THE FIRST TIME IN YEARS

"The Booth Brown House, which now serves as a safe place for youth to turn, began as a safe haven for unwed mothers," The Salvation Army Central Territory,
which owns the Booth Brown House, states on its website.

"Started in the early 1900s as The Salvation Army Women’s Home and Hospital, the facility moved to its current location – 1471 Como Ave. W. in St. Paul – and
became The Salvation Army Booth Memorial Hospital in 1913."

Fox News Digital reached out to The Salvation Army Central Territory for comment by email.

Bazell said that when she was 23, she looked through public birth records and was able to track down the woman she thought was her birth mother.

The woman welcomed Bazella into her fold. Bazella was able to learn intimate details about her birth, including that she was originally named Kelly Jean.
</item 131>

<item 132>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
This Sparkle Snowflake Embroidered Jumper is scattered with embroidered snowflakes for a subtler nod to the season, while its comfort fit and a dash of cashmere
adds a layer of snugness to its elegant style.

Appreciate the quieter moments

(The White Company)

Just because it’s a season of fun and entertainment, you don’t have to rush through it all. Find time to relax with a long bath, treat yourself to a lie-in on
Sunday morning or pour yourself a glass of wine as the log fire crackles in the background.

This Motion Sensor Plug In Electronic Diffuser is a great little gadget that delivers the ideal amount of relaxing scent at the touch of a button. Simply add
your favourite scent oil and the motion-activated sensor helps you to control when it’s released, providing a tranquil atmosphere in whatever room you choose to
use it.

When you find time to put your feet up, give your toes some extra comfort and warmth with a pair of Cashmere Bed Socks.
</item 132>

<item 133>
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
</item 133>

<item 134>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
This season, NFL’s Thanksgiving Day games created history. Across all the three games, the NFL recorded an average viewership of 34.1 million. These figures
surpassed last year’s record viewership of 33.6 million. Furthermore, the combined unduplicated audience for all three games reached 133 million, marking the
second-highest total audience on Thanksgiving, surpassed only by last year’s numbers.

These figures paint a pretty one-sided picture, but the choice is much more nuanced. Comparing the NBA Christmas Day Games and NFL Thanksgiving Day Games comes
down to personal preference. Each tradition holds its own significance, adding to the diverse fabric of American sports culture. Whether one prefers the slam
dunks and three-pointers of the NBA or the hard-hitting action on the football field, both traditions offer a festive and entertaining way to celebrate holidays
with family and friends.

Are the NFL’s new decisions threatening the NBA’s Christmas Day dominance?
</item 134>

<item 135>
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
</item 135>

<item 136>
At 37, Alexandra found herself broke, heartbroken and living with her parents (The Age, 2023-11-25T18:00:00+00:00)
We’ve also worked out our perfect system for sharing the load; they’ll cook dinner for half the week, for example, and we’ll cook the other half, so the
division of labour has been a positive experience. Loading The most challenging aspects? They’re retired, so they’re home a lot. And I work from home, so it’s a
little tougher for me than it is for Dane, who works in an office. I get lots of invitations from my mother-in-law to join her and her friends for lunch or
coffee when I’m supposed to be working, which is probably not the worst thing to complain about. Despite our love for his parents, the anxiety Dane and I have
been feeling has increased as time’s gone by. So much so that we’ve just agreed to move into a friend’s holiday home, sight unseen, even though we’ll have to
move back in with Dane’s parents during the times the friend wants to use it, such as at Christmas.
</item 136>

<item 137>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
They’re really exploring something vastly different. It doesn’t end up that you go back into that little box of ‘this is a marriage, we’re living together’. It
just doesn’t do that.”

Every relationship is different, living in the public eye or not. Although living separately may not be an issue for some couples, there can still be some major
signs that it’s time to leave a relationship behind. “When there is no stone left unturned, or when they have tried every single combination possible to make
the relationship function and yet it doesn’t, that’s the time to pull the plug,” Winter added. “They’ve done their individual work and they have done the work
together and ended up in the same place.”

Will and Jada’s relationship could end in a variety of ways. The celebrity couple could stay separated, move back in together as a married pair, or they can get
a divorce.
</item 137>

<item 138>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 138>

<item 139>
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
</item 139>

<item 140>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
The United States of America is home to several entertaining sports and leagues. However, football and basketball have resonated more deeply with the majority
of the population than other offerings. Since their inception, the two sports have captured the imaginations of the fans and captivated them with their
entertaining offerings—namely, the NFL and the NBA. The NBA and the NFL share a fierce rivalry because they stand out as the two preeminent professional sports
leagues in the United States. While the NFL enjoys greater popularity within the United States, the NBA far outperforms its counterpart in global popularity and
impact.

America’s Favorite Video Today

Both leagues have crafted their own festive traditions with the NFL’s Thanksgiving Day games and the NBA’s Christmas Day matchups. These special events have
become cherished customs, captivating fans in their unique ways. Thanksgiving Day games are as intertwined with Thanksgiving as turkeys, while Christmas Day
games have become as synonymous with Christmas as eggnog and presents.
</item 140>

<item 141>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
"But she was always very, very focused on helping others and maybe helping our children."

THIS NEW YORK MAN IS CHALLENGING YOU TO RUN 50 MILES IN 31 DAYS IN MEMORY OF HIS DAD: 'NO EXCUSES'

Timlin-Scalera was not a Mombie herself — but she loved the spirit of the effort, her husband said.

"It makes me feel proud and happy that my mom is out there dancing and raising money for a cancer cure." — Victoria Garin

"We've been very connected to the Mombies since Rebecca's diagnosis," Scalera said of his wife.

"It's such a heavy topic and it’s hard to create an event that people want to be a part of and enjoy where, at the same time, they are helping to fight a deadly
disease that impacts so many women. But putting the fun in it was always the key."
</item 141>

<item 142>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
"Merry Christmas" has a whole new meaning for a woman who gets to spend holiday time with her birth mother after a nearly 40-year search that revealed she may
have been switched at birth.

"It means the world for me to be with my mom at the Christmas holiday," Diane Bazella, 64, of Minnetonka, Minnesota, told Fox News Digital in a phone interview.

"It’s all about love," she added. "My prayers have been answered, and my heart is full. We both hope we have many more Christmases to spend together."

COUPLE ADOPTS FLORIDA BABY WHO WAS ABANDONED IN THE WOODS ABOUT AN HOUR AFTER HER BIRTH

Enjoying Christmastime with her oldest child — and only daughter — has been a long time coming for Sherri Geerts, 81, of Sunnyvale, California, Geerts told Fox
News Digital.

"It’s a story with a good ending," Geerts told Fox News Digital.
</item 142>

<item 143>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Kalmus, trailed by a reporter, buzzed around the homestead like a giddy kid, hiking back and forth to a home in an eco-village near the Possibility Alliance
where he was living and working on his research. He tramped down a forest trail in bare feet, paused work for a midday dip in a shady stream and never changed
his T-shirt.

He ground his coffee with a mortar and pestle, thumbed through a book of Enneagram personality types on the porch with his son Zane and listened to Ethan’s
stories about sailing across the Atlantic in a cargo ship to avoid the carbon emissions of flying.

“I feel met by Peter,” Sarah Wilcox-Hughes said of Kalmus. “I don’t feel like there are many people prioritizing the needs of the planet as he is and we are.”

Kalmus found life in Belfast, and at the Possibility Alliance, slower, richer and more connected to the natural world.
</item 143>

<item 144>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 144>

<item 145>
26-year-old with $145,000 in student debt can't afford Christmas. She's giving 'affordable gifts or combining gifts with my older sister' (Fortune,
2023-12-23T15:13:12+00:00)
“I’ve mostly been trying to think of affordable gifts or combining gifts with my older sister,” said Johnson, a non-profit worker in Citrus Heights, California.

Plauché and Johnson are just two of the millions of people who had to start paying back student loans after the Biden administration ended the three-year
payment pause.

“We know that the holidays are often a very joyful time of the year and an expensive one every year,” said Courtney Alev, consumer financial advocate at Credit
Karma. “With federal student loan payments just resuming, it’s going to add another often very significant line item into holiday budgets.”

If student loan payments are cutting into what used to be your holiday budget, here are some recommendations:

THE PRESSURE IS REAL

From family expectations to social media and TV ads showing lavish gifts, many people feel that the only way they can show love is to spend a lot of money.
</item 145>

<item 146>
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
</item 146>

<item 147>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
SARAH MICHELLE GELLAR, FREDDIE PRINZE JR REVEAL SECRETS BEHIND THEIR LONG-LASTING MARRIAGE

"They know they can’t break [those rules]," he said. "Friendships come and go. I tell my kids all the time that family is forever. So, we have rules, and
they’ve got to follow [them]."

Gellar told Us Weekly in 2020 that as parents their "expectations are a little higher than most."

"I think [our children] know what the rules are," she said at the time. "We have [family dinner] as many nights as we can. We have no phones at the table. We
sit, we all have dinner together."

Ashton Kutcher and Mila Kunis

Ashton Kutcher and Mila Kunis have been married since 2015 and share two children, daughter Wyatt, 9, and son Dmitri, 6.
</item 147>

<item 148>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Outsiders are now aware that Jada and Will have been separated since 2016, but the timeline of her relationship with Alsina is still fuzzy. Indeed, the terms of
Will and Jada’s separation are still unknown to the public and in some cases, having separate relationships can give couples the clarity they need about their
marriage.

“What’s pivotal here is, what was the agreement? Did we agree to separate to work on ourselves for the purpose of coming back together again?” Winter said. “Did
we agree to separate and just be alone for a while and not have that discussion? And in the second case, if you have an affair, sometimes it can bring you back
to the original person. You can get whatever you need to achieve or gain a different perspective, allowing you to decide if you want to come back or leave for
good.”
</item 148>

<item 149>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
CLICK HERE TO GET THE FOX NEWS APP

"Even if it's a pine cone covered in peanut butter and bird seed for loved ones to use as a bird feeder, the gift came from the heart and a beautiful lesson was
learned — that’s the best Christmas gift of all," she said.
</item 149>

<item 150>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

How can there be "Joy To the World" when there is so much sorrow on Earth?

How can there be thoughts of sleigh bells jingling, chestnuts roasting on an open fire or Jack Frost nipping at our noses when war rages in Israel and Ukraine,
and deep hatred of God's chosen people continues seething in our nation's streets?

Henry Wadsworth Longfellow, one of America's greatest poets, thought the same exactly 160 years ago.
</item 150>

<item 151>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
How worried are they about getting it wrong? Turns out, not very. Andrews and McDonald know what good advice looks like, and how to give it. “I think the best
advice is often not a statement – it’s a question,” says Andrews. “It’s listening to what someone’s dilemma is, then posing a question that helps them
re-frame.” As two women who are constantly being asked for advice, what are the questions they ask themselves? “What’s the next thing?” says Andrews, without
hesitation. “I’m constantly wondering, what’s the next show that isn’t out there.”

Advertisement
</item 151>

<item 152>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
The respect they have for each other is clear, and it’s why they work so well together. Since launching Shameless, their lives have been entwined. Since
meeting, they have been through break-ups, engagements and now weddings. When Andrews tied the knot with her long-term partner Mitchell Rees last December,
McDonald was a bridesmaid. Now, McDonald is planning her own wedding, to partner Oliver Keogh, which will take place next year. Years ago, when discussing when,
or even if, they each wanted to have kids, it was a conversation they knew they needed to have not just as friends but as business partners. “How do we do this
and have a family if the whole business is relying on us showing up together at the same time?” Zara McDonald “I hate that we had to do this, but it was like,
how do we have kids?” says McDonald.
</item 152>

<item 153>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
Converse shoes, $130, from Hype DC. Credit: Hugh Stewart Says McDonald, “If I was to psychoanalyse us, I’d say we felt guilty for having that platform that
young.” But that imposter syndrome is nowhere to be seen in 4am, in which Andrews and McDonald are happy to take their rightful place as agony aunts to young
Australian women. In it, readers trust Andrews, McDonald and other Shameless columnists with their quandaries on everything from infidelity to sibling rivalry.
The book comes at a time when many young women have trust issues. TikTok is serving eating-disorder content to those already struggling, influencers and
celebrities post undisclosed advertisements, and algorithms work to push everything from egg-freezing to injectables. Everywhere young women look, someone is
making money off them. Zara McDonald (left) wears Venroy mini dress, $200. Michelle Andrews (right) wears Venroy shirt, $280, and pants, $280.
</item 153>

<item 154>
‘Is this worth it?’: The difficult questions the Shameless founders have had to ask each other (The Age, 2023-10-07T18:00:00+00:00)
says McDonald. “How do we do this and have a family if the whole business is relying on us showing up together at the same time?”

Advertisement

The only way to ensure it wouldn’t be an issue was to create a contingency plan. In their case, that plan involved expanding Shameless Media by growing the team
and up-skilling junior employees. While neither Andrews nor McDonald sees kids in her near future, they found it reassuring to work towards a solution.
Regardless of the topic of conversation, whether it be personal or work-focused, the two try to be completely honest with each other. “We realised with every
honest conversation we had, our relationship was so much better – it was far more intimate,” says McDonald. The relationship McDonald and Andrews have with
Shameless listeners is also based on trust. Their podcast episodes are meticulously well-researched, book recommendations are solid and the advice given via
their Ask Shameless newsletter aims to always hit the mark.
</item 154>

<item 155>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
He and Rachel married in 2018.

His drinking was out of control by then. He would down a six-pack of IPAs in 20 to 30 minutes for a quick buzz. Blacking out was a regular occurrence. His
behavior tested his marriage, but there was a draw between him and Rachel like a north pole to south.

After the Bills lost to the Houston Texans in the wild-card round of the 2019 playoffs, Poyer was crestfallen. He says he drank heavily every day for five
weeks. At one point Rachel rid their home of all alcohol, but he would still sneak what he could.

Rachel says her husband hid alcohol from her beneath bathroom cabinets and other places “like a child.”

He was close to losing her.

The drinking, he realized, was an attempt to relieve stress — stress from football expectations and stress from family life. He was a worrier, except with a
drink in his hand.

Poyer went to an Alcoholics Anonymous meeting. Then another, and another.
</item 155>

<item 156>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
However, you don’t need to have a big meal to celebrate your Friendsgiving, as there are many ways to change up your usual plans this year.

Here’s a list of activities that you could do for Friendsgiving that aren’t the typical sit-down dinner.

Shopping at local holiday markets

(Getty Images)

While Christmas is still over a month away, many cities in the US already have their holiday-themed markets up and running. And since Friendsgiving isn’t
necessarily held on the Thanksgiving holiday, why not use it as an opportunity to check out some new shops?

For example, in New York City, Bank of America is currently hosting its annual Winter Village at Bryant Park in Manhattan. At the beloved New York City spot,
there’s a wide variety of food vendors, so you and your friends can take your pick at what you want for dinner and dessert.
</item 156>

<item 157>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
He added, "It's powerful. It's a powerful song."

‘AMERICAN PIE’ ICON DON MCLEAN ON AI: ‘IT’LL BE BETTER THAN WHAT PASSES ITSELF OFF AS MUSIC TODAY'

The Grammy-award honoree, Songwriters Hall of Fame member and BBC Lifetime Achievement Award recipient's "Christmas Memories: Remixed & Remastered" features
McLean's take on other such Christmas classics and beloved holiday standards as "Winter Wonderland," "Let It Snow," "The Burgundeon Carol," "White Christmas,"
and more.

He said that after he and his band re-recorded and remixed "Winter Wonderland," for instance, featuring bass player Jim Ferguson on the new version, he told the
others, "My God, this sounds like a whole different song."

The refreshed and upgraded songs felt so "dynamic" to him, he said, compelling him to want to get out the new album this holiday season.
</item 157>

<item 158>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Sure, everyone in that room is trying to hold things together. Mary Jane wants to impress Norman, Harry wants to impress Norman and Mary Jane, Peter loves Mary
Jane but doesn’t dare hurt Harry, and Aunt May is finishing what’s presumably a dope turkey, in an attempt to care for all of them.

It’s the trying that counts: Life can be hard, weird, and cruel, but while sitting down for a meal with our nearest and dearest, maybe for at least a little
while, we won’t need to have it all figured out.

Not all Spider-Man Thanksgiving dinners end up falling apart, and some succeed in reminding Peter that he isn’t alone. The first season of The Spectacular
Spider-Man ends with a bang: One of Peter’s closest pals, Eddie Brock, has become Venom, and has threatened everyone Peter holds dear. This comes just after
Peter himself was infected by the symbiote, and went through the now-iconic throes of pushing everyone away.
</item 158>

<item 159>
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
</item 159>

<item 160>
Bride defended after asking mother to walk her down the aisle instead of stepfather (The Independent - Life and Style, 2023-11-27T18:21:04+00:00)
From there, things move faster but the kids were on board for things to move on.”

The mother specified that it was clear to her children that her husband “was not going to be filling the role of a dad in their lives”. She added that her
partner “was fine with that, as long as he was respected and they could work toward being a caring family”.

She continued to note that while she had a close relationship with Calla, it was “extremely tough” for her child to lose her father. She specified that while
her child has a good relationship with her stepfather, “it comes nowhere close to the bond she had with her dad”. She also shared that she continued to get
close to her daughter after she turned 12, before recalling a point in Calla’s childhood when she asked her mother to walk her down the aisle.
</item 160>

<item 161>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
As Halloween looms up ahead, a cohort of Connecticut moms has been rehearsing their dreadful dance moves and creating creepy costumes in preparation for an
annual neighborhood performance on October 31 — all to raise money for breast cancer research.

"It’s a bonding experience," Kate Garin, 39, an accountant in Fairfield, Connecticut, told Fox News Digital.

"Many in our group are survivors," she said, "so to be able to connect with women and share stories and have someone to turn to if, God forbid, this happens to
you, it’s very touching. It’s incredible how strong these women are and how amazing they are. And we’re having a lot of fun while raising money."

TO RAISE MILLIONS FOR CANCER CHARITIES, ONE CEO WILL TREK ACROSS THE SOUTH POLE: 'A RISK WORTH TAKING'

The Mombies — a group of nurses, doctors, lawyers, accountants and more — meet in secret for several weeks before Halloween.
</item 161>

<item 162>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
Here’s what we found.

City of Winter

Linda Codega, Ennie Award-winning entertainment journalist

My friends and I still talk about the weekend we spent playing City of Winter. With lightweight rules but a heavy emphasis on the kind of ephemera usually
reserved for much crunchier games, creating space for this game is almost as important as who you chose to play it with. Characters travel along a cloth map
that illustrates a landscape with only barest indications of topography; the focus instead relies on themes of assimilation, diaspora, and — most importantly to
the narrative — baggage. As a family of immigrants (bound by blood or by choice), players describe their home, their traditions, and then, as a darkness comes
from the west side of the map, they leave it all behind, choosing what traditions and rituals they pick up from the places they visit and what they hold on to
from their homeland.
</item 162>

<item 163>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
This isn’t the first time that Jada and Will have taken some time apart from each other. During a 2020 episode of her Facebook Watch series, Red Table Talk,
Jada disclosed that while she and Will were separated amicably, she had a relationship with singer August Alsina, describing their involvement as an
“entanglement”.

Throughout their marriage of 26 years, the A-listers have made it clear that divorce was never in the cards. Jada furthered that belief during a preview for an
interview with Today’s Hoda Kotb, which aired on 13 October. “I made a promise that there will never be a reason for us to get a divorce,” she said. “We will
work through, whatever. I just haven’t been able to break that promise.”

Of course, outsiders aren’t fully aware of the “heavy-duty work” that Jada and Will have done throughout their marriage.
</item 163>

<item 164>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Made from recycled fibres, and with a detachable hood filled, this down-filled quilted puffer will embrace you in a pillowy cuddle.

When it comes to New Year’s celebrations, you’ll want to make sure your fizz is served in peak condition, ready for those corks to pop. This Champagne Trug is a
party essential. Hand-soldered in nickel-plated stainless steel just fill it with ice and it will chill your Champagne to perfection. It also makes a great
statement piece, announcing that yours is the place to go back to during the festive period and beyond.

Explore more
</item 164>

<item 165>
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
</item 165>

<item 166>
Arnold Schwarzenegger, Reese Witherspoon parent with tough love: 'Learning from failure' (FOX News - Entertainment, 2023-10-10T08:00:40+00:00)
I want to know who they’re with, where they’re going. Even now that they’re driving, I want them to text me when they arrive and when they’re heading home."

LIKE WHAT YOU’RE READING? CLICK HERE FOR MORE ENTERTAINMENT NEWS

Bure explained that they "work hard to keep our communication open and talk through any situation" and they are "always willing to listen."

"But I don’t always say yes," she added. "My goal as a parent is not to make my kids happy but to guide them to be respectful, curious, responsible, resilient,
kind, giving and thoughtful adults."

NATASHA BURE PRAISES MOM CANDACE CAMERON FOR HER FAITH, BEING 'BOLD' AMID BACKLASH

Kristen Bell and Dax Shepard

Kristen Bell and Dax Shepard share two daughters together, Lincoln, 10, and Delta, 8, and have been married for 10 years.
</item 166>

<item 167>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Joe Manchin of West Virginia. He doesn't talk much about politics on social media or in interviews. Clark has donated to candidates on both sides of the aisle.
Upon his departure, The Wall Street Journal reported that he was considering running for governor of Texas, but two people familiar with his thinking say it's
not happening anytime soon. Flexport told CNBC that an employee's politics are not relevant in personnel decisions. "Ryan Petersen does not care at all about
anyone's political or personal affiliations. That is their business," the spokesperson said. "It is inappropriate for any employee to spend an excessive amount
of time during work hours on activities unrelated to their role." A person familiar with the female executive said her noncorporate endeavors were largely
related to charitable organizations. Clark has largely remained silent since he was forced to resign on Sept. 5, though in private he's expressed frustration at
how his former team was being treated by Flexport, according to people close to him.
</item 167>

<item 168>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
And here we are. It’s kind of serendipitous and magical.

Mulligan: Yeah. It’s very special. The impostor syndrome is very real, but I find myself bouncing back and forth between the feeling of — When Wayne Brady says
something like that, you sort of can’t accept something that nice. So you deflect it away. But also, I feel like there’s something that would be too glib and
dismissive to not be cognizant about the incredible fortune that we’ve had.
</item 168>

<item 169>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
SISTERS IN SYNC: 4 ARE PREGNANT AT THE SAME TIME WITH THEIR BABIES, IN 'COMPLETE SHOCK'

Bazella said that looking back, however, she never had a strong bond with the woman she thought was her biological mother, according to those birth records she
had found.

The woman then died in 2000.

"She was raising younger children," Bazella said of the woman she thought was her biological mother. "She had a lot going on. There just wasn’t that bond."

Still searching for a connection, Bazella decided in 2017 to see if maybe her birth father had other children.

‘Shocked and confused’

So, Bazella took a home DNA test — a technology that was newer on the market — and the results brought more confusion: She didn't match with any of her known
relatives.
</item 169>

<item 170>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
I think you have those things in play, hopefully, you can overcome whatever obstacles."

WATCH: CHRIS STAPLETON ON KEY TO SUCCESSFUL MARRIAGE WITH WIFE OF 16 YEARS

Morgane sings background on 10 of her husband's songs on his album "Higher" and is also a producer on the project. Stapleton’s wife spends every performance
with him on stage with a tambourine in hand.

While Stapleton got his big break in the country scene eight years ago with his album "Traveller," he has previously addressed other challenges he has faced .
He recently revealed he and his wife started going to therapy together.

Morgane has been the country star’s muse for nearly two decades. The two met while working at neighboring music publishing companies on Music Row. Chris and
Morgane tied the knot in October 2007.

The Stapletons share five children , three of them boys under 6.
</item 170>

<item 171>
Country music couples Tim McGraw, Faith Hill and Garth Brooks, Trisha Yearwood share tips to lasting marriages (FOX News - Entertainment,
2023-11-27T11:00:44+00:00)
The rule that works for them? "It’s always family first."

CLICK HERE TO SIGN UP FOR THE ENTERTAINMENT NEWSLETTER

WATCH: KEITH URBAN TALKS OPENING THE 2023 ACM AWARDS AND HIS MARRIAGE WITH NICOLE KIDMAN

"It's balanced, so it means it goes out of balance sometimes, and we just put it back in balance," Urban told Fox News Digital ahead of the 2023 ACM Awards this
year. "It's never perfectly in balance, but we get it back on track."

Kidman and Urban, both Australian, met in 2005. Kidman had previously been married to actor Tom Cruise, with whom she adopted two children over the course of
their marriage.

The lovebirds are parents to Sunday Rose and Faith Margaret.
</item 171>

<item 172>
8 authors and their 8 gift book picks for this holiday season (TechCrunch, 2023-12-01T16:05:15+00:00)
Wiggins and Jones cover the idea of data from the advent of statistics through today. The book is well-researched, as you’d expect from a couple of Columbia’s
top professors, but it’s also an interesting and engaging read. It’s a perfect gift for anyone who wants to know how our data-driven society got to where we are
today and where it might take us tomorrow.

Barr Moses

Barr Moses is the CEO and co-founder of Monte Carlo, a data observability startup. She also co-wrote a technical book on the topic: O’Reilly’s “Data Quality
Fundamentals: A Practitioner’s Guide to Building Trustworthy Data Pipelines,” sharing advice on achieving reliable data at scale.

Book recommendation: “Dare to Lead: Brave Work. Tough Conversations. Whole Hearts,” by Brené Brown

Reading a Brené Brown book is like tackling the Sunday crossword puzzle – equal parts challenging and rejuvenating – and Dare to Lead is no different.
</item 172>

<item 173>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Will Smith has spoken out about his “tumultuous” relationship with his wife, Jada Pinkett Smith, while speaking to a crowd of fans in Baltimore, Maryland.

The 55-year-old actor took the stage at the Enoch Pratt Free Library on 18 October, as he made an appearance at a press event for his wife’s book, Worthy,
alongside their two children – Jaden, 25, and Willow, 22.
</item 173>

<item 174>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Marvel built its comic book revolution on the back of one idea: rendering colorful superheroes as relatable. In the mid 20th century, DC do-gooders were
essentially square-jawed Sunday school teachers, which let Marvel corner the market on heroes with human depth and fragility. The Fantastic Four were vulnerable
to insecurity and in-fighting. The X-Men represented the cost of bigotry on a wide scale.

But Spider-Man represented this new wave best. Consumed by youthful everyman angst and desperate to find balance in his life, Spider-Man is broadly sympathetic.
We identify with his struggles and his little glimmers of connection and triumph — which makes him the perfect superhero for Thanksgiving. And Spider-Man
writers know it.

Thanksgiving has a complicated history, tied to the roots of American colonialism, and more recently processed through a lens of joyful capitalism. But feeding
friends and family is perhaps one of the most humane acts we can pursue.
</item 174>

<item 175>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
Jada then praised her children for how they’ve helped her grow, adding: “My children, they’re little gurus. They’ve taught me a deep sense of self-acceptance.”

On 16 October, Will broke his silence on his wife’s comments during an interview with the New York Times. The outlet noted that he said his partner’s memoir
“kind of woke him up” and that he has now realised she is more “resilient, clever and compassionate than he’d understood”.

“When you’ve been with someone for more than half of your life, a sort of emotional blindness sets in, and you can all too easily lose your sensitivity to their
hidden nuances and subtle beauties,” Will added.
</item 175>

<item 176>
Woman switched at birth spends holidays with birth mom after decades-long search: 'Feel at peace' (FOX News - Lifestyle, 2023-12-15T09:30:54+00:00)
While she has found a place with her birth parents, Bazella knows she may never solve the mystery of how she was switched at birth.

"I lost 39 years," Bazella said. "There’s a lot of grieving with that."

Still, Bazella said she believes she's found unconditional love with her mother.

"It's overwhelming for me coming from where I have been," she added.

"I always felt like I was kind of in survival mode and alone. I finally feel at peace with everything, which is really nice."

CLICK HERE TO GET THE FOX NEWS APP

As for Geerts, she said she hopes to make up for lost time.

"One of the main dreams is that we stay healthy and I live long enough, like a hundred years at least — so we can make up some of this time," Geerts said.
</item 176>

<item 177>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
After years of getting along, some tension began to show in 2022. Spears and Federline both shared negative posts on social media about the other, which they
both deleted. Soon after, Preston and Jayden did a rare interview with ITV to discuss the situation.

While Jayden clarified that there was "no hate" involved towards anyone, he said that "it will take a lot of time and effort" to fix their relationship with
their mother. He clarified, "I 100% think this can be fixed. It's just going to take a lot of time and effort. I just want her to get better mentally. When she
gets better, I really want to see her again."

In a message directly to Spears, he said, "I love you a lot, I hope for the best for you. Maybe one day we can sit down like this and talk again."

LIKE WHAT YOU’RE READING?
</item 177>

<item 178>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
He went on to explain that he’s “happier than [he’s] ever been in [his] entire life” and praised Jada for continuing to be by his side.

“I have achieved every single thing I have ever wanted in my entire life. There is not one thing left that I desire in this world - all of the awards, all of
the money, the family - everything I’ve ever dreamed,” he said. “And those dreams were largely built on the foundation of Jada’s sacrifices. There were many
times when Jada put her career aside so I could follow the dreams of mine.”

The Fresh Prince of Bel-Air star thanked his wife for putting him “before herself” and for maintaining a good relationship with his ex-wife Sheree Zampino. Will
and Zampino share a 30-year-old son, Trey Smith, who was also present for the book event at the Enoch Pratt Free Library.
</item 178>

<item 179>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Retailer memberships will pay for themselves (eventually)

To get early access to Black Friday and Cyber Monday deals — or to get access at all — some retailers offer memberships. Most are familiar with Amazon Prime,
which offers a free 30-day trial and unlocks special prices on top of free shipping and other perks, but there are others. Costco is another popular example
that’s been around for a while. Its $60 membership pays for itself quickly with holiday purchases, especially if you buy food products in bulk (this is outside
of Polygon’s purview, but you cannot beat its deal on Kerrygold butter).

Walmart Plus costs $99 per year ($50 for a limited time), and serves as a ticket to get in on deals before other Walmart shoppers, plus other perks. Note: You
won’t get early access to deals with its free 30-day trial; you must be a paid member to earn access, so hit “Skip trial for Early Access” when signing up.
</item 179>

<item 180>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
</item 180>

<item 181>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
“It’s an LAT partnership, meaning ‘living apart together,’” Winter said. “While everybody is at a different point as to why they are doing this, the centre
point is the same: the preservation of the partnership is paramount. Separations can also be beneficial if both individuals are working on themselves and have
the mutual goal of reuniting, or making their relationship better. However, that doesn’t necessarily mean that their improved relationship will result in them
living together again.”

On the other hand, dating coach Jacob Lucas - who’s based in the UK - acknowledged that not all separations end in resolutions. When couples opt not to live
together anymore, it could create an emotional disconnect between them. If a lack of connection occurred before couples separated, that separation doesn’t
necessarily make the issues go away. In fact, Lucas believes that in these situations, couples could also be avoiding the inevitable breakup for the sake of
comfortability.
</item 181>

<item 182>
Jada Pinkett Smith reveals why she and Will Smith never signed a prenup (The Independent - Life and Style, 2023-10-16T15:48:10+00:00)
During an interview with Hoda Kotb for Today, which aired on 13 October, the actor confirmed that she and her partner have been living “completely separate
lives” for the past seven years. However, according to Jada, their choice to live in separate homes doesn’t mean that they’ll be getting divorced anytime soon.

“I made a promise that there will never be a reason for us to get a divorce,” she said. “We will work through whatever. And I just haven’t been able to break
that promise.”

When asked why she and Will didn’t “just amicably divorce,” Jada simply replied: “We don’t want to.”

She then explained how her family shaped that decision, as she and the King Richard star share two children - Jaden, 25, and Willow, 22. Will also has a
30-year-old son, Trey, who he shares with ex-wife Sheree Zampino. “We love our family and we love each other.
</item 182>

<item 183>
Jada Pinkett Smith and Will Smith have been separated since 2016 - when should couples just get divorced? (The Independent - Life and Style,
2023-10-16T13:41:30+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Longtime Hollywood couple Will Smith and Jada Pinkett Smith sent shockwaves around the world this week when the Red Table Talk host revealed that she and the
actor have been separated since 2016. Both Jada and Will have previously doubled down on their stance against getting a divorce, but her recent reveal about
their lengthy separation poses a new question: When should couples just get a divorce?
</item 183>

<item 184>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
Here is Zechariah 14:20: "And on that day there shall be inscribed on the bells of the horses, ‘Holy to the Lord.’ And the pots in the house of the Lord shall
be as the bowls before the altar."

The verses in Exodus 28:33-35 talk about the bells ringing on Aaron's robe as he ministers in the holy place before the Lord.

And Psalm 150 says, "Let everything that has breath, praise the Lord."

Popular Christmas songs have their place, including wonderful tunes like "Silver Bells," "White Christmas" and "The Christmas Song (Chestnuts Roasting On An
Open Fire)."

VIRAL POST EXPLAINS THE ‘REAL’ STORY BEHIND RUDOLPH THE RED-NOSED REINDEER

Even songs about Rudolph, and Frosty the snowman, and walking in a winter wonderland all warm our hearts during the holidays.
</item 184>

<item 185>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
BREAST CANCER SURVIVOR SAYS HER 120-POUND WEIGHT LOSS HELPED SAVE HER LIFE: 'STRONG, CONFIDENT AND HEALTHY'

Scalera said his wife was surprised to learn how few funds actually go into breast cancer research.

"I think most people we talk to are completely shocked because of all of the money that's raised by ‘pink awareness’ and other activities, which are great — not
much of that money goes into research," Scalera added.

"When Rebecca found out, she immediately was motivated. She said, ‘I'm going to take all my skills and all my ability and create this foundation.'"

Timlin-Scalera died of metastatic breast cancer in 2019.

While her mission was personal, Scalera said his wife was focused on the future.

"Rebecca was hoping that she could accelerate treatments and that she would be a beneficiary of it," Scalera said. "But she was always very, very focused on
helping others and maybe helping our children."
</item 185>

<item 186>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
In a recent poll from the American Psychological Association, 41 per cent of US adults said their stress levels increased from November to January when compared
to other months of the year. Nearly 50 per cent of Americans also described their stress level during the season as “moderate”.

Everyone has different concerns leading up to Christmas, Hanukkah, or New Years - from family drama at the dinner table to a small spats with your mother about
decorations. With what can be stressful events, it only begs the question: do you really want to bring your partner into the mix? While it’s important to
eventually introduce your loved ones to your significant other, relationship experts believe there are some discussions you should have beforehand, especially
during the holidays.

Speaking to The Independent, Rachel Zar - a licensed marriage and family therapist at Spark Chicago Therapy - acknowledged that while every family is different,
there’s a variety of problems that could arise during the holiday season - mainly because we put too much pressure on having a joyful holiday.
</item 186>

<item 187>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
“Sometimes it can be helpful for them to know about the dynamics that they’re stepping into and how they can best support you. Frankly, they should be aware if
there is tension or if there is stress within your family.”

(Getty Images)

Communication before the holidays goes both ways, and there are things that your family should know about your significant other too. “If there’s something
about your partner that could be surprising to your family, or that’s a notable difference from who someone you’ve brought home before, tell your relatives
that,” Zar said. “Let’s set your family and partner up for success.”

Before bringing your significant other home for the holidays, you may want to express to your family how you wish for them to feel included - such as
incorporating your partner’s family traditions into your own celebration. However, Zar advised against oversharing information before Christmas. You still want
your family and partner to connect in person, rather than hearing about each other through the grapevine.
</item 187>

<item 188>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
Or, it could have a simpler meaning - the holidays being an opportunity to bring two important people in your life together and get to know each other.

Regardless of what your relationship with your family is like, deciding how and when to introduce your partner to your loved ones is entirely up to you. “I
don’t think there’s ever going to be a perfect time for folks,” Lurie said. “I think it’ll depend on the relationship between the two partners and also on the
family dynamics, and what feels more comfortable for all parties. I don’t think there’s going to be a right or wrong time for the introduction.”
</item 188>

<item 189>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
That isn’t necessarily a cause for concern, as long as you inform your significant other about the interworkings of your family dynamics.

“I think that we tend to be our best relational self when we’ve really done the work around understanding all of our past relationships,” Zar explained. “You
can tell your partner: ‘I don’t have a close relationship with my brother, and here’s why. Here are the intentional choices that I’ve made around it.’ Or you
can say: ‘Here’s my chosen family. These are the people who are important to me.’ Your significant other will see that you’ve been introspective and have
takeaways around how you’ve navigated your family’s origin.”

As long as you and your partner have discussed your relationship expectations - both before and during the holidays – introducing them to your family may deepen
your relationship and could be a step in the right direction.
</item 189>

<item 190>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Steinhauser said that a series of interviews and introductions with politicians and media figures at that year’s Conservative Political Action Conference
offered access to a wider conservative audience. The Epoch Times was a “supporting sponsor” for this year’s conference.

“They take advantage of every opportunity,” Steinhauser, who is not currently working for The Epoch Times, continued. “They studied digital marketing. They
learned how to work the system. And they did it. They're smarter than people give them credit for, and they’ve got the money to back it up.”

As a nonprofit, The Epoch Times is exempt from most federal taxes. Its mission, according to tax filings, is independent journalism, “outside of political
interests and the pursuit of profit, for the public benefit and to be truly responsible to society.”

Neither the chairman nor the editor-in-chief of The Epoch Times returned multiple requests for comment. Representatives for The Epoch Times have previously
defended it against critical reporting, labeling reports of the paper’s conservative mission, and its penchant for misinformation, “smears.”
</item 190>

<item 191>
Connecticut moms prowl neighborhood as zombies to raise money for breast cancer research (FOX News - Lifestyle, 2023-10-28T11:00:24+00:00)
But putting the fun in it was always the key."

Cancer Couch is volunteer-run and privately-funded — and 100% of the money raised is matched and goes directly to fund metastatic breast cancer research at two
cutting-edge labs at the world’s leading cancer centers, Dana-Farber Cancer Institute and Memorial Sloan Kettering.

BREAST CANCER DRUG COULD HAVE POTENTIALLY SERIOUS SIDE EFFECT, NEW RESEARCH REVEALS

Scalera said Cancer Couch is a family endeavor.

His children, Bella Scalera and Luca Scalera, who now are first-year students in college and in high school, have been involved from the get-go.

"We, as a family, cover all the expenses of the foundation," Scalera said.

Since 2017, the Mombies have raised over $170,000 for Cancer Couch — and that gives Scalera hope for the cause his "intelligent, highly motivated, Division 1
athlete, psychologist" wife worked to establish.
</item 191>

<item 192>
Looking for a book to read? Here are 14 tips for October (The Sydney Morning Herald, 2023-10-01T21:04:20+00:00)
Particularly family, and particularly her mother, who took her own life at 46 and about whom Davidson has been unable previously to write to her own
satisfaction. She is acutely aware that her version of the truth “can bury another’s”, but this one is hers.

Stone Yard Devotional

Charlotte Wood, Allen & Unwin, $32.99. October 3 Another reckoning with a mother’s death, this time in a novel from the sure hands of Charlotte Wood. A woman
arrives at some sort of religious community having turned her back on her husband, their life and the metropolis. What is she fleeing and what are her demons?
It’s not all peace and tranquillity in the community, which has collective crises to deal with, while her previous life won’t leave her alone. Written in a
spare prose, the consistently brilliant Wood delivers yet again. Will Murdoch help Trump again?
</item 192>

<item 193>
Dear Disney: If you want to last another century, lay off the legacy (Polygon, 2023-12-12T16:01:00+00:00)
And yet Disney and its fans apparently keep forgetting that, and keep clinging to the past with such ardor that it does their idol’s legacy a disservice.

There’s a time and place for the past

Nostalgia isn’t a bad thing, nor is it entirely at odds with Walt Disney. Even in his quest for innovation, Walt was a nostalgic guy who idealized “the good old
days,” to the point where he modeled the entrances of his theme parks after how his hometown looked at the turn of the 20th century. I, certainly, am not immune
to Disney nostalgia. I love Disney. I have multiple Disney-themed plushies. I teared up when I watched Once Upon a Studio. I launched an entire yearlong content
package so I could celebrate Disney.

But nostalgia is a potent ingredient, and it works best in the Disney recipe for success when it’s on the side: in celebratory shorts, theme-park parades, and
collectible merchandise. Not when it’s the main offering.
</item 193>

<item 194>
Every movie and show coming to Netflix in November (Polygon, 2023-11-01T12:00:00+00:00)
Over the course of two-episodes, discover your new favorite comedian.

Available Nov. 29

American Symphony (Netflix Documentary)

Bad Surgeon: Love Under the Knife (Netflix Documentary)

From Netflix: This shocking docuseries about one of the biggest frauds in modern medical history exposes a thoracic surgeon famous for groundbreaking
achievements in the field of regenerative medicine.

Available Nov. 30

The Bad Guys: A Very Bad Holiday (Netflix Family)

From Netflix: Mr. Wolf and his crew of animal outlaws realize they’ll need to restore the city’s Christmas spirit to keep their annual holiday heist afloat.

Family Switch (Netflix Film)

From Netflix: Jess and Bill Walker are doing their best to keep their family connected as their children grow older, more independent, and more distant. When a
chance encounter with an astrological reader causes the family to wake up to a full body switch, on the morning of the most important day of each of their
lives, can the Walkers unite to land a promotion, college interview, record deal and soccer tryout?
</item 194>

<item 195>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
It’ll make for much cuter family photos, I assure you.

Price: $19.99 Hanna Andersson

Custom Face Socks Who doesn’t want to see their loved ones’ faces when looking at their feet? These eclectic socks from DivvyUp make for a silly gift for the
kids or a fun one for an adult when featuring said children. You can choose up to three faces to plaster across a pair of socks in up to 14 colors, and all you
need are some photos with decent resolution and good, consistent lighting.

Price: $24+ DivvyUp

Chatbooks Subscription Photo Book Photo albums are a time-honored treasure, but having the actual time to make them is the hurdle that dooms most family photos
to a life spent dormant in cloud storage. With a monthly Chatbooks subscription, you take photos from your phone and easily assemble them in a 30-page photo
book, one you can have delivered straight to your door with minimal effort.
</item 195>

<item 196>
The 5 biggest mistakes parents make at Christmastime, according to a parenting expert (FOX News - Lifestyle, 2023-12-09T19:46:55+00:00)
Pressures are high for parents and caregivers around the holidays.

That means there’s room for error, according to parenting expert Hannah Keeley, who offered up some of the biggest mistakes parents tend to make at
Christmastime.

In an email she sent to Fox News Digital, Virginia-based Keeley identified the top five holiday blunders that parents often make.

HOME FOR THE HOLIDAYS? HERE'S HOW TO AVOID STRESS AROUND FAMILY MEMBERS, ACCORDING TO EXPERTS

Here are the mistakes Keeley thinks parents should try to avoid.

Diving right in …

1. Creating unrealistic expectations

Parents who make a "must-do" Christmas list that’s a "mile long" at the "first sniff of peppermint mochas" are perhaps setting themselves up for failure — and
Keeley said she empathized with this instinct.

Doing the most could lead to a season of disappointment, she warned.

CHRISTMAS TREE SHOPPING?
</item 196>

<item 197>
This Christmas let your home be the centre of the celebrations with these festive ideas from The White Company (The Independent - Life and Style,
2023-10-13T15:00:43+00:00)
Embrace the magic of Christmas

(The White Company)

From counting down the days with an Advent calendar, to making your own decorations, or simply digging out your favourite festive fashions, the season is full
of little moments that make Christmas so unique, so give yourself time to enjoy the wonder of it all.

This Snowy Advent Calendar will appeal to younger members of the family – a charming penguin with 25 numbered pockets that you’ll have fun filling with treats
and gifts. Made from super soft velboa faux fur, no-one will be able to resist giving it a cuddle when its pockets are finally empty.

You’ll also find an Advent Calendar that comes packed with daily indulgent treats in its 25 drawers. We’ve had a sneak peak and can reveal it contains candles,
shower gels, nail creams and more seasonal scents and wellness goodies – 25 moments of joy!

These days, everyone loves a Christmas jumper, but you can still keep snug with a touch of elegance while dressing for the season.
</item 197>

<item 198>
Travis Kelce says he tried to delete his ‘nonsense’ tweets before they went viral (The Independent - Life and Style, 2023-11-25T14:50:53+00:00)
In an interview withWSJ Magazine published on 20 November, Kelce described how much he admires Swift’s skills as a musician. “I’ve never been a man of words.
Being around her, seeing how smart Taylor is, has been f***ing mind-blowing. I’m learning every day,” he explained.

Although he acknowledged the public attention his personal life has received because he’s “never dated anyone with that kind of aura around them,” Kelce
specified that he’s not letting the media affect his relationship.

“But at the same time, I’m not running away from any of it,” he said. “The scrutiny she gets, how much she has a magnifying glass on her, every single day,
paparazzi outside her house, outside every restaurant she goes to, after every flight she gets off, and she’s just living, enjoying life.

“When she acts like that I better not be the one acting all strange.”
</item 198>

<item 199>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
Perhaps we should think of it as self-parenting.

Good groups for elders

Age UK has a database of social activities and groups for older folk

The Walking Football Association keeps keen amateur footballers playing long into their 50s and 60s

Action for Elders offers social and exercise programmes

The Centre for Ageing Better provides information on working and living as an older person

u3a, a charity collective, provides local opportunities for people no longer in work to acquire new skills and knowledge

Annabel Streets is the co-author of The Age-Well Project: Easy Ways to a Longer, Healthier, Happier Life (Piatkus) and co-founder of The Age-Well Project
</item 199>

<item 200>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feelings of loneliness spike during the holidays, meaning that there’s a good chance you’ll feel even more like Peter Parker when late November rolls
around.

It’s what makes the Thanksgiving scene in the 2002 Spider-Man film so engaging. That whole movie is an exercise in heart-on-your-sleeve sweetness. Everyone
who’s seen it knows the Thanksgiving dinner rapidly descends into chaos, with Norman Osborn ominously sticking his fingers into Aunt May’s sweet-potato
casserole, figuring out Spider-Man’s secret identity, and delivering a grossly sexist diatribe to his son Harry, leaving Harry and Mary Jane at odds with each
other. Aunt May and Peter clearly wind up with a ton of leftovers after everyone else storms out.

But for Peter, who’s just lost his Uncle Ben and has been facing the initial trials of being Spider-Man, there’s a nice moment of personal respite at the
opening of that scene, where he walks into a room where he knows he’s loved, bearing an offering of cranberry sauce,.
</item 200>
=== END ITEM id=f64c4ef3ad387a09 ===
