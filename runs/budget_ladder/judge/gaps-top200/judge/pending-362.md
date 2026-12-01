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

=== ITEM id=87ad2d7a5d4cff71 ===
Gold sentences and facts:
Sentence 0: We identify with his struggles and his little glimmers of connection and triumph — which makes him the perfect superhero for Thanksgiving.
  Fact 0.0: People identify with the superhero's struggles.
  Fact 0.1: People identify with the superhero's little glimmers of connection and triumph.
  Fact 0.2: Identifying with the superhero makes the superhero the perfect superhero for Thanksgiving.
Sentence 1: Apart from the food - arguably the main component of the day - the holiday is a beloved time of year when Americans come together to celebrate what they are thankful for, either with family or friends.
  Fact 1.0: Thanksgiving is a holiday.
  Fact 1.1: The food is arguably the main component of Thanksgiving day.
  Fact 1.2: Thanksgiving is a beloved time of year.
  Fact 1.3: Americans come together during Thanksgiving to celebrate what they are thankful for.
  Fact 1.4: Americans celebrate what they are thankful for with family or with friends during Thanksgiving.

Retrieved items:
<item 1>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
At the risk of diminishing its accomplishments, I’m going to make a comparison that should cut to the quick for interested parties: This is the most A Short
Hike-alike that I’ve discovered yet, and I’ve been chasing that singular high for years. So if you have a lazy weekend afternoon and want to spend it playing —
not gaming, but playing, in the joyous, unstructured sense of a day in the park — I can’t recommend this li’l game enough. —Chris Grant

Related Lil Gator Game has the heart of Wind Waker and the adventure of Breath of the Wild

34. Starfield

Developer: Bethesda Game Studios

Where to play: Windows PC and Xbox Series X

Starfield had so much to prove, it’s easy to lose sight of what it accomplished: top-tier world-building, a fantastically customizable ship builder, and
Bethesda’s most engaging combat to date.
</item 1>

<item 2>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
"They’ve been part of a fabric of our region from Indigenous people until today."

Urann saw what cranberries could be far beyond the land of the Pilgrims.

"I felt I could do something for New England," Urann told the Associated Press in a story that ran around the nation on Thanksgiving in 1959.

CLICK HERE TO GET THE FOX NEWS APP

"You know, everything in life is what you do for others."

To read more stories in this unique "Meet the American Who…" series from Fox News Digital, click here .
</item 2>

<item 3>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
There’s a visible growth in her arc especially considering her profession as a journalist. Yes, she’s Peter’s love interest, but that’s not everything she’s
there for. Players can easily see it happening throughout the game’s duration.

The verdict?

ADVERTISEMENT Article continues below this ad

It’s obvious to expect that a lot of fans who didn’t like MJ’s missions in the first installment won’t like her this time as well. But considering how she was
before and how she’s in Spider-Man 2, the overall change is quite praiseworthy. Things are different this time, thankfully.

MJ’s missions are now having some actual meaning attached to them rather than acting like fillers. Players who want to have a few interesting moments aside from
the main quests featuring Miles and Peter can have a sense of finishing well-designed stealth quests. Mary’s gameplay missions end up increasing the overall
quality of Spider-Man 2.
</item 3>

<item 4>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
One of the Miles-specific side quests involves learning about the artistic history of Harlem, and it entwines the real-life histories of Josephine Baker,
Langston Hughes, and Charlie Parker with the fictional history of SHIELD and other Marvel properties. An early mission shows off Insomniac’s technical chops
with a section that cleverly borrows a trick from Ratchet & Clank: Rift Apart. Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to
break free of expectation and canon.

[Ed. note: Spoilers follow for Spider-Man: Across the Spider-Verse.]

The recent Spider-Man: Across the Spider-Verse has an obsession with “canon events,” pivotal moments in a Spider-Man’s life that the film’s villain, Spider-Man
2099, is dedicated to maintaining across the multiverse.
</item 4>

<item 5>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
The tart, colorful cranberry's native habitat around the Pilgrim settlement in Plymouth, and its ascension to a uniquely vibrant place on America’s Thanksgiving
dinner table, are something of a coincidence — and a 20th-century phenomenon.

Credit cranberry king Marcus Urann, a true innovator of American agriculture.

"When the Pilgrims first set foot on Cape Cod … they may have well stepped on the American cranberry."

Urann, most notably, invented cranberry sauce — at least the commercial canned cranberry jelly central to Thanksgiving celebrations nationwide today.

The bookish boy from Maine became an influential college scholar and then a Boston attorney before giving up the bar for the bogs.

Urann purchased cranberry farms in Massachusetts early in the 20th century. He introduced a way to put cranberries in a can in 1912.

Cranberries are one of the few fruits native to the northern United States. But they have only a brief autumn harvest from late September to early November and
a short shelf life.
</item 5>

<item 6>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
The tiny berries were usually plucked from dried vines by migrant workers. But cranberries, each filled with four chambers of air, float easily.

Urann realized the bog could be floated, the berries agitated from their vines, and easily rounded up while floating in the water.

Urann teamed up with fellow leaders of cranberry farming John Makepeace and Elizabeth Lee to create Ocean Spray, still headquartered in Massachusetts to this
day.

The name is synonymous with cranberry juice and cranberry sauce.

Ocean Spray is one of the world's most successful farming cooperatives. It's helped spread cranberry farming around the country and around the world — and put
cranberry juices and sauces in international markets.

Ocean Spray cranberry sauce remains its signature product. The company first sold its cranberry sauce nationally in 1941 — its ridged cranberry gel a familiar
site on Thanksgiving tables around the United States.
</item 6>

<item 7>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
And for the score: Thom Yorke. Yes, Radiohead Thom Yorke.

Where other directors would have obsessively recreated a source text, rebooting it into something unrecognizable, Guadagnino’s film is an homage — the sort of
movie you imagine Argento would make with the budgets and creative freedom afforded by tech companies trying to buy cultural capital. It’s more political. More
grotesque. The ending is just more.

The truth is 2018’s Suspiria and the original Suspiria should be enjoyed together. In the past, that’s been a challenge, with the original film being
surprisingly difficult to watch — especially if you prefer streaming. But this month, Criterion Collection has you covered, allowing for one of the most batshit
double features of your life. —CP

Oct.
</item 7>

<item 8>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
You play as Peppino Spaghetti, a chef who must race up the pizza tower in order to defeat the existential threat posed by Pizzaface, an enormous floating pizza
that also happens to be sentient. Super normal stuff. To get there, you platform through a series of levels, picking up speed as you zoom through enemies and
obstacles. It’s easy to get into a flow state.

Pizza Tower also beautifully captures the essence of the Wario Land series. The game is delightful to look at, with an irreverent art style that’s referential
to late-’90s and early-2000s cartoons, and absurd enemies and animations. Levels are also chock-full of secret rooms, passageways, and treasures, making it hard
to put down and fun to replay. —N. Clark

Related Pizza Tower is platformer paradise for Wario freaks

37.
</item 8>

<item 9>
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
</item 9>

<item 10>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
In addition, a new children's book based on his song "Vincent" ("Starry, Starry Night") is in the pipeline and there's been a great deal of renewed interest in
"Vincent," his tribute to tortured artist Vincent van Gogh, he said.

"Vincent" was the second single off his "American Pie" album. The song was a hit both in the U.S. and the U.K., landing at No. 1 on the singles chart in
England.

On social media even in 2023, fans of the song continue to pour out personal feelings and insights about it — with some even saying they've broken down in tears
upon hearing the song again after many years.

"I am here to tell you: [People] do feel things, but they don't have anybody out there who's giving them anything to feel."

McLean said, "I want to share something on this point.
</item 10>

<item 11>
‘I see myself as a royal’: artist Vincent Namatjira on colonialism, satire and his great-grandfather’s legacy (The Guardian, 2023-10-16T14:00:44+00:00)
The artist and the former US president share the same birthday. Photograph: Courtesy the artist and This Is No Fantasy

“See, humour,” Vincent says of the latter, pointing to the cake knife his painted self holds ambiguously between a planet Earth-themed chocolate cake and the
then US president’s abdomen.

Vincent often describes his art as a weapon, and despite moments of levity there’s a keen edge of subversion informed by his years in the systems these powerful
figures preside over.

skip past newsletter promotion Sign up to Saved for Later Free newsletter Catch up on the fun stuff with Guardian Australia's culture and lifestyle rundown of
pop culture, trends and tips Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more
information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy
.
</item 11>

<item 12>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
“[Co-writer] Jeff Rendell and I, we grew up in Massachusetts, which is the birthplace of Thanksgiving; it’s a huge deal there and in school it’s really shoved
down your throat – you go to these pilgrim recreation villages, there’s a school play, a parade…” Roth explains. “So growing up we always thought, ‘Why isn’t
there a Thanksgiving slasher film?’ Grindhouse gave us the opportunity to try out all the kills we’d already had floating around in our heads.” A
pilgrim-inspired killer terrorises Plymouth, Massachusetts in Thanksgiving – his name is John Carver. Over the years, the resulting trailer – campy and explicit
and horrific as it was – came to be touted by genre aficionados as “the best horror movie never made”. Well, until now. “It’s really down to the fans, badgering
me year after year,” Roth jokes of how Thanksgiving came to be a real movie.
</item 12>

<item 13>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
During the next 30 years, he built his bog holding into a complex throughout southeastern Massachusetts."

MEET THE AMERICAN WHO FIRST PLANTED APPLES IN THE COLONIES: WILLIAM BLAXTON, ECCENTRIC SETTLER

The report of his death added, "He formed a cooperative which eventually dominated the industry, and organized a canning operation which grew into the
industry’s single biggest buyer and distributor."

Cranberries were available only in the autumn and only fresh when Urann bought his first cranberry bog in 1906.

Ocean Spray reports today that fresh cranberries account for only 5% of the fruit's production — a testament to the exponential explosion of the industry
inspired by Urann.

They are sold internationally as sauce in juice, much as Urann first conceived in 1912.

The United States is easily the world’s largest grower of a fruit essential to the flavor of its national holiday dinner table.
</item 13>

<item 14>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
We do, in the back half of the video, race through a ton of new show announcements.

Don’t think I was going to ignore that, Sam!

Mulligan: I would say too, to Sam’s point, I think internally, we’re just “us.” We’re a comedy company and we have enough glibness and irreverence to have a
healthy sense of humor about something like a brand change, internally as a company. We’re like, Yes, this is something that of course we’re having fun with,
and I think you can see the, like, tongue-in-cheek-ness in the video itself, which is super fun, but also very earnest celebration of all the amazing work that
everybody that works on the platform has done.

I would say, Susana, the obviousness of it is a testament to how tapped in you are.
</item 14>

<item 15>
How shooting Beyoncé and Kamala Harris made this photographer famous too (The Age, 2023-11-27T23:00:00+00:00)
In Albany, Georgia, a football flies through the air, a father in dress shirt and tails twirls a child, and a young boy rides a toy truck. Vastness focuses on a
teenage boy who stands patiently as his younger siblings stretch his wildly elongated sleeves out beside him; nearby, a dog sits listening to a violinist. These
carefully staged set-ups are evidence of Mitchell’s desire to establish a new visual narrative for black Americans.

Advertisement

“I think that I am part of a longer lineage of black artists who have considered how they respond to the Western historical art canon, but also it’s 2023, and
it’s a new day and I think beyond just responding to that canon, we’re trying to use the limited language of pictures to try and imagine what personal and
unencumbered freedom looks like for young black men and women today,” he tells me when we chat in New York in the lead-up to the Triennial.
</item 15>

<item 16>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
And here we are. It’s kind of serendipitous and magical.

Mulligan: Yeah. It’s very special. The impostor syndrome is very real, but I find myself bouncing back and forth between the feeling of — When Wayne Brady says
something like that, you sort of can’t accept something that nice. So you deflect it away. But also, I feel like there’s something that would be too glib and
dismissive to not be cognizant about the incredible fortune that we’ve had.
</item 16>

<item 17>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Retailer memberships will pay for themselves (eventually)

To get early access to Black Friday and Cyber Monday deals — or to get access at all — some retailers offer memberships. Most are familiar with Amazon Prime,
which offers a free 30-day trial and unlocks special prices on top of free shipping and other perks, but there are others. Costco is another popular example
that’s been around for a while. Its $60 membership pays for itself quickly with holiday purchases, especially if you buy food products in bulk (this is outside
of Polygon’s purview, but you cannot beat its deal on Kerrygold butter).

Walmart Plus costs $99 per year ($50 for a limited time), and serves as a ticket to get in on deals before other Walmart shoppers, plus other perks. Note: You
won’t get early access to deals with its free 30-day trial; you must be a paid member to earn access, so hit “Skip trial for Early Access” when signing up.
</item 17>

<item 18>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Galaxy-spanning faction quests give you plenty to do, but it’s the side quests that really make you feel like the captain in something Star Trek adjacent:
generation ships and superhero hideouts and colonies of clones. There’s good sci-fi here for those willing to make the journey.

It’s true that the game oversold the idea of a galaxy with over 1,000 planets, a number that pales in comparison to the game’s most obvious competitor, No Man’s
Sky. It’s a shame this became so much of the focus thanks to Bethesda’s marketing, because that same focus obscured the absolutely fascinating new game plus
mode at the game’s heart. Consider this: No Man’s Sky is the game that realizes the universe’s infinite number of planets, while Starfield realizes the
universe’s infinite number of possibilities. —Clayton Ashley

33.
</item 18>

<item 19>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The question is whether it’s ludicrous fun or just sappy shenanigans? Wahlberg’s Dan Morgan, who has to go on a Las Vegas road trip with his blissfully unaware
family after his cover is blown, dispatching goons while carrying his youngest in a BabyBjorn and stunt driving in a family minivan are positive signs. Michelle
Monaghan (True Detective) plays Mrs Morgan, who quietly thinks her husband is a little vanilla, and the fine Irish actor Ciaran Hinds (There Will Be Blood) goes
full villain. November highlights: The Buccaneers placed a modern teen lens on Edith Wharton’s period marital drama, while Godzilla and pals returned for
Monarchy: Legacy of Monsters and space race alternate history For All Mankind reached the 21st century.

Advertisement
</item 19>

<item 20>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 20>

<item 21>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
New on Prime Video

Freaks vs. the Reich

Where to watch: Available to stream on Prime Video

Genre: Superhero/circus war movie

Run time: 2h 21m

Director: Gabriele Mainetti

Cast: Claudio Santamaria, Aurora Giovinazzo, Pietro Castellitto

This offbeat Italian superhero movie follows a group of circus performers in World War II who are sought after by the Nazis and team up to stop them. I have
heard it’s funny, sweet, and has strong action — definitely on my weekend watchlist.
</item 21>

<item 22>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
In an uncharitable light, it plays as performative, as an older relative getting worked up over a police brutality Facebook post. It’s too early to decide how
this film tags into our present historical moment, or how it will be remembered. We all have many viewings of and conversations about Killers of the Flower Moon
ahead of us.

A true master

This century has seen Scorsese zigging and zagging as always, but because he’s following his own varied interests, not because he’s moving from compromise to
compromise, as he once had to in order to continue working. An artist who spent the first 30 years of his career desperate for autonomy finally got it, and now
he’s taking full advantage: telling difficult stories, setting his own mega-budgets, and demanding every minute of run time he feels each picture demands.

He’s used this autonomy to revisit his work and revise the record, creating great new films as well as adding crucial addendums to past work. He’s blazing new
trails and adding new layers to his style.
</item 22>

<item 23>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For me, it’s more a necessity than anything else. So it’s not often that a piece of media — or anything, really — leaves me with the feeling that I need to make
something, to spend time in the kitchen reveling in the tedium of chopping and the sizzle of onions frying.

Venba elicited that urge, reminding me that food is not just something to keep me alive, but something to be cherished. Venba is a cooking game that focuses on
an immigrant family that’s moved from India to Canada. Food transcends the story by way of simple cooking minigames as I move through the chapters of main
character Venba’s life — moments that switch between painful and heartwarming. Venba packs as much heart in its one-hour playtime as games 30 times its size.
—N. Carpenter

Related Venba expands the boundaries of the cooking genre

Top 25

25.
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
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Your time — and money — is precious. Polygon’s What to Buy has rounded up the best in gaming hardware, entertainment, tabletop, merch, and toys, and how to get
them for the best value, so you spend less time shopping and more time enjoying.

Finding the best controller for playing PC games is a more personal journey than it sounds. It’s got to be comfortable to use, with every button, stick, and
trigger easily in reach. It’s also important that you’re getting the features you want. For example, those might include easy setup on PC, good battery life,
multi-platform compatibility, and accessibility options, like the ability to remap buttons and adjust stick or trigger sensitivity.

At Polygon, we play games on a lot of consoles and platforms — both new and old. Our staff has a wide variety of preferences and needs. We’ve come together to
share our favorite PC-ready controllers.

Microsoft Xbox controller

On the Polygon team, the Xbox controller got the highest number of endorsements of any controller.
</item 25>

<item 26>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
The game’s narrative remains intact, no matter what. There never occurs a feeling of the devs trying too hard to make it seem like her missions are stretching
out of their boundaries.

Although they are designed well this time but one has to commend Insomniac’s team to keep a limit on not making MJ’s gameplay moments seem forced or going
beyond a certain point. They serve their purpose without affecting the main plot of Marvel’s Spider-Man 2 or overlapping with Peter or Miles’ stories. In a way,
each character has been given a good amount of time to shine. At times, it may feel like MJ’s playable sequences should have been extended. But it’s nice to see
that the devs decided to not do that; sometimes less is more and fine.

Despite Spider-Man 2 being more of a Peter’s story (in its entirety), MJ’s role has been given equal significance too. There’s a visible growth in her arc
especially considering her profession as a journalist.
</item 26>

<item 27>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Our best-of-the-year list reflects that range.

How the Polygon top 50 list works

Every year, the staff’s film fans create individual ballots to reflect their top movies, with an option to rank them numerically or just weight them. We use
these ballots to generate a collective list, weighted by strength of opinion to make sure a much-seen mainstream movie doesn’t have too much advantage over a
terrific but underseen indie. And then we put it all out there for your enjoyment. The top 10 picks on each our staff’s lists will be listed in the comments.

Any movie released in the US this calendar year is eligible, but since we are publishing this in early December, some December releases are underrepresented. We
hope you’ll find a new favorite here on our list of the best movies of 2023.

Honorable mentions Movies that received votes but did not crack our top 50: The Pope’s Exorcist, Bottoms, Rye Lane, No Hard Feelings, Hundreds of Beavers, Evil
Dead Rise, Guardians of the Galaxy Vol.
</item 27>

<item 28>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Sound of Freedom

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Crime thriller

Run time: 2h 11m

Director: Alejandro Gómez Monteverde

Cast: Jim Caviezel, Mira Sorvino, Bill Camp

One of the most surprising (and controversial) box-office hits of the year, Sound of Freedom purports to be a true story about stopping child trafficking. The
truth is much more complicated than that.
</item 28>

<item 29>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
Then you have Best Buy’s My Best Buy Plus and Total memberships, costing $49.99 and $179.99, respectively. As for what each offers, check out Best Buy’s page
that spells it all out. This page details all of the exclusive deals, which can help you quickly recoup the cost of the membership.

Amazon Prime members get free games and DLC all year

Amazon offers freebies for Prime members ’round the calendar year, not just during the holiday months. Those offerings expire over time and new ones are added,
and Amazon’s suite of giveaways has improved over time.

We collect all of the latest free games and DLC that Amazon is giving away right here. To give you a taste, Rage 2, Star Wars: Knights of the Old Republic, and
Doom 3 are some of what’s up for grabs right now.

You’ll get price matching if you shop at the right time

Some major retailers are ensuring price protection on purchases right now.
</item 29>

<item 30>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

If there’s one thing we love here at Polygon, it’s the Halloween season.

We cover horror year-round, whether it’s the best horror movies you can stream at home or the best horror movies on Netflix, and generally, we have our finger
on the undead pulse of the newest and ghastliest releases in horror. We even have a list of the best horror movies of the year (ranked by scariness, of course).

Even still, Halloween is an especially spooky time of year, and it warrants special attention and celebration.
</item 30>

<item 31>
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
</item 31>

<item 32>
Dear Disney: If you want to last another century, lay off the legacy (Polygon, 2023-12-12T16:01:00+00:00)
And yet Disney and its fans apparently keep forgetting that, and keep clinging to the past with such ardor that it does their idol’s legacy a disservice.

There’s a time and place for the past

Nostalgia isn’t a bad thing, nor is it entirely at odds with Walt Disney. Even in his quest for innovation, Walt was a nostalgic guy who idealized “the good old
days,” to the point where he modeled the entrances of his theme parks after how his hometown looked at the turn of the 20th century. I, certainly, am not immune
to Disney nostalgia. I love Disney. I have multiple Disney-themed plushies. I teared up when I watched Once Upon a Studio. I launched an entire yearlong content
package so I could celebrate Disney.

But nostalgia is a potent ingredient, and it works best in the Disney recipe for success when it’s on the side: in celebratory shorts, theme-park parades, and
collectible merchandise. Not when it’s the main offering.
</item 32>

<item 33>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Today’s 5.5% rate is definitely an improvement on last year’s 2.9%. But it’s nothing compared to the years preceding COVID-19, such as 2017, where we were
seeing growth of 18% or more.

Inflation is making an impact but not as much as the worry around consumer spending, said Adobe, which said that spending is being led actually by more
discounts to encourage buying, rather than less buying of more expensive products. That leads one to wonder what kind of impact that’s having on retailers’
margins.

“Cyber Week is off to a strong start with Thanksgiving driving a record $5.6 billion in online spend as consumers took advantage of strong discounts and
continued their shopping plans, virtually,” said Vivek Pandya, lead analyst, Adobe Digital Insights, in a statement. “Mobile shopping hit an all-time high, as
shoppers took to their smartphones to get the best deals during holiday gatherings, further solidifying mobile’s growing importance in e-commerce.”
</item 33>

<item 34>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
Mulligan: Yeah.

Reich: So, thank god for that bit of (it turns out) foresight, happy accident — which is we get to strut our stuff in lots of different ways despite the fact
that we’re beholden to these shows, which, so long as Dropout continues to be successful, will never be canceled? Because...?

Mulligan: Yeah, “no gods no masters” is a pretty exciting place to have found that [success]. And to Sam’s point too, yeah, every time that I go, Woof, we make
a lot of this show, I turn around and see the ghost of my absolutely starving 25-year-old self being like, [sarcastically] Oh, you got big problems, huh? Ohhh,
big guy got big problems! Wow! [villainously] I’ll kill you. And then I go, Ah, yes, back to it.

Reich: Yeah, I watch myself performing at the New York Renaissance faire.
</item 34>

<item 35>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to break free of expectation and canon

Narratively, juggling two Spider-Mans requires a different kind of deftness. Two villains new to the series take center stage — Kraven the Hunter and Venom — as
well as a returning cast of nearly every villain from the previous two games. Without delving into spoilers, a large majority of that cast is sidelined early
on, leaving Kraven and Venom as our principal antagonists, albeit with large roles for returning villains the Lizard (who made a brief appearance in Miles
Morales) and Mister Negative. There are others besides them that should delight comic fans, setting up future conflicts for either expansions or the presumed
Spider-Man 3 to tackle. If what you come to Spider-Man for is spectacle and villainy, Spider-Man 2 has the goods and then some.

As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up.
</item 35>

<item 36>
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
</item 36>

<item 37>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
(If you can get past the Frankenstein-ification of the boroughs, that is. RIP Chelsea.)

There are hints of greater thematic aspirations within Spider-Man 2. Questions about mass incarceration, recidivism, and reintegration into society for formerly
incarcerated people; worries about the surveillance state and what we give up when we engage with modern technology. These things appear, however fleetingly, in
Spider-Man 2, but there isn’t enough time to elaborate on any single one in the unrelenting march of set-piece after glorious set-piece.

But I’m glad they’re there, anyway. Because if we’re going to retell a story, we ought to retell it anew. Canons were made to be broken, and Spider-Man 2 swings
in that direction. With a sequel teed up by the game’s final act, I’m eager to see where Insomniac goes with that momentum. Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct.
</item 37>

<item 38>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
He’s a new person, but that doesn’t erase his history. It’s a wonderful coda to a superb trilogy. —PV

39. Theater Camp

Directors: Molly Gordon, Nick Lieberman

Cast: Jimmy Tatro, Ben Platt, Molly Gordon, Noah Galvin

Where to watch: Hulu, or for digital rental/purchase

All great camp movies are about found family, and there are few subcultures that theme fits better than theater kids. Theater Camp, from Molly Gordon and Nick
Lieberman, is well aware of this and plays its excellent (and specific) jokes to the cheap seats for an audience it knows has felt its characters’ pains and
joys themselves.

What Theater Camp understands best about its subjects is that being a theater kid means never really leaving a stage. It’s all performance, whether it’s for an
audience, your best friend, your campmates, or alone to yourself. And it doesn’t really matter if you’re laughing or crying, as long as you enjoyed the show.
—AG

38.
</item 38>

<item 39>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The cast (including Tom Hanks, Scarlett Johansson, Jason Schwartzman, Jeffrey Wright, Sophia Lillis, Edward Norton, and many, many more) navigate familial
death, meaningless plaudits, and that alien visitor with the same straight-faced aplomb. This may not be a movie designed for passionate emotional response, but
as usual for Anderson, it’s remarkably specific, idiosyncratic, beautifully assembled, and absolutely intentional. —TR

5. How to Blow Up a Pipeline

Director: Daniel Goldhaber

Cast: Ariela Barer, Lukas Gage, Forrest Goodluck

Where to watch: Hulu, or for digital rental/purchase

An unconventional adaptation of the controversial 2021 nonfiction novel, How to Blow Up a Pipeline applies the ethos of the book (which argued sabotage is a
necessary part of environmental activism) to a fictional scenario.
</item 39>

<item 40>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The idea is that, since you’re never that far from flat ground, completing your route is more a game of mind over matter. You don’t “finish” a problem. You
“solve” it. Like a puzzle.

When it comes to rock climbing, Jusant just gets it in a way few other games — if any — have.

To be clear, Don’t Nod’s Jusant isn’t technically about bouldering. (A climbing game where you’re never more than 12 feet off the ground would have precisely
zero stakes.) But it’s an apt conduit for the spirit of bouldering, in that every route you traverse is a problem to solve. By alternating triggers to dictate
which hand goes on which handhold, you navigate these problems. Environmental hazards and a pesky stamina wheel make things progressively trickier. You’re
always clear on your heading. (It’s up.) Figuring out how to get there is another matter.
</item 40>

<item 41>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 41>

<item 42>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
As Gracie and Elizabeth obsess over little details, May December lets Melton make the case for the quiet, seething corruption at the heart of the film. —ZM

Top 10

10. Showing Up

Director: Kelly Reichardt

Cast: Michelle Williams, Hong Chau, John Magaro

Where to watch: Digital rental/purchase

Lizzy (Michelle Williams) is a 30-something artist living on campus at her hometown art school. She wants two things in life: time to prepare for her
exhibition, and her landlord, Jo (Hong Chau), to fix her hot water heater. Superficially, there’s little more to Lizzy’s plight, for the better. Director and
co-writer Kelly Reichardt never permits the stakes to rise too high or the plot to get too complicated. Because this film, at its core, is about working artists
working in less financially stable mediums, like ceramic figurines and trippy visual projections.
</item 42>

<item 43>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
Galactic travel! 2D Mario, conversely, defaulted to a vessel for nostalgia.

I can say with confidence that Wonder shares those early games’ inventiveness, and their disregard for what should and shouldn’t be in a Mario game. When
playing Wonder, I’ve imagined how it came to be: In my fantasy, since the ’90s, every time a Nintendo developer had an idea that “didn’t fit the tone” or
“wasn’t Mario enough,” they wrote it into a notebook. And eventually, with no space left, someone had the gall to say, “Let’s turn this stuffed notebook of
chaos into a game. Because why shouldn’t Mario be an elephant? Why shouldn’t Wigglers wear roller skates? And why shouldn’t Luigi skydive?”

Wonder’s creators have so many new ideas to share that their creativity is unapologetically wasteful, which I say as a compliment. Many gimmicks in Super Mario
Bros.
</item 43>

<item 44>
At Christmas, Don McLean sings the praises of 'Silent Night,' other holiday classics: 'My mother's favorite' (FOX News - Lifestyle, 2023-12-17T09:00:48+00:00)
McLean said, "I want to share something on this point. Jack Nicholson, who is a very smart man, said something very important here. He said, 'I don't think the
American public wants to be moved anymore.' He doesn't think people want to feel things. And I am here to tell you: They do feel things, but they don't have
anybody out there who's giving them anything to feel."

He went on, "It's all spectacle and empty. For example, we have a terribly, terribly empty political situation right now. I've never seen anything like it in my
life. Everywhere you look, there's an empty suit. Nobody's got any brains. They don't know how to use the English language — it's pathetic."

McLean said that "this is where music comes in. It can help you. It can help you feel better — but we have to get over things.
</item 44>

<item 45>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
Mary’s gameplay missions end up increasing the overall quality of Spider-Man 2. All things considered, it is great to see Insomniac improving on this aspect
instead of removing it completely.

ADVERTISEMENT Article continues below this ad

Marvel’s Spider-Man 2 is now available on PlayStation 5 worldwide.

Watch This Story: The Console Wars Are Heating Head-to-Head: Xbox and PlayStation Fans Battle Over Which Custom Controller is Better, Starfield or Spider-Man 2?
</item 45>

<item 46>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Alex Hirsch’s paranormal comedy show about 12-year-old twins Dipper and Mabel, who solve supernatural mysteries in their great-uncle’s home in rural Oregon, is
the perfect entry point for young horror-loving audiences. It’s a pastiche of The X-Files, Twin Peaks, and Adventure Time all rolled into one, with the
freewheeling, funloving spirit of a summer vacation. There’s tons of fantastic episodes to choose from, but if you’re looking for an especially spooky one to
get in the Halloween spirit, you can’t go wrong with “Northwest Mansion Mystery.”

A ghost has taken up residence in the mansion estate of the wealthiest family in Gravity Falls on the eve of their annual party, and Dipper has been enlisted to
exorcize it. Upon arriving at the mansion, Dipper and popular girl Pacifica Northwest uncover a dark family secret that’s been buried for generations, one that
threatens to not only tarnish the family’s reputation, but engulf the entire town.
</item 46>

<item 47>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
A Haunting in Venice is his best yet, as Branagh’s confidence as director and performer in this mode only continues to grow. It’s perfect fall viewing.

Quiz Lady

Where to watch: Available to stream on Hulu

Genre: Comedy

Run time: 1h 39m

Director: Jessica Yu

Cast: Awkwafina, Sandra Oh, Will Ferrell

Sandra Oh and Awkwafina play a pair of estranged sisters who try to win big on a game show to pay off their mom’s debts. The supporting cast includes Will
Ferrell, Jason Schwartzman, Tony Hale, and the late Paul Reubens.

New on Prime Video

Freaks vs.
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
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
While it’s often viewed as a day for Americans to express what they’re grateful for, that doesn’t mean that everyone will celebrate. More specifically, the
event has been viewed as deeply controversial over the years, due to the contentious history of the first Thanksgiving celebration in the 17th century.

The holiday has been linked to instances of cultural appropriation, with some Americans believing that its history is frequently white-washed, prompting them to
condemn or ignore Thanksgiving as a whole.

However, the holiday itself has inspired another tradition of Friendsgiving – which can be held before, during, or even after the 23rd of November this year.
The activity typically consists of a celebration with close pals since some Americans don’t have the opportunity to return home for the holidays.

Over the years, people have celebrated Friendsgiving in a similar vein as Thanksgiving, with everyone sitting around the table for one big feast. It’s also
often done in a potluck style, with each guest bringing their own dish to contribute.
</item 49>

<item 50>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 50>

<item 51>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
The Kill Room

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Dark comedy thriller

Run time: 1h 38m

Director: Nicol Paone

Cast: Joe Manganiello, Samuel L. Jackson, Uma Thurman

Joe Manganiello stars as a hitman turned artist in this funny comedy about how the worlds of fine art and high crime aren’t so separated after all. When he
turns to art as a method of laundering money, the hitman becomes an unexpected overnight sensation in the high-art scene.
</item 51>

<item 52>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
Coming back to the ‘Wake Up’ mission, she’s seen sneaking past the hunters but she’s also capable of performing Takedowns on them. It wasn’t the case in the
previous title. Her missions have become better now with the devs actually spending time on giving her a chance to fight.

Coming back to the stun gun part, MJ is pretty skilled in using it, during missions like ‘Good Men’, thanks to her training with Sable. Also, now she’s got the
option to even run away and hide when spotted by enemies. The playability factor around her has increased a lot compared to being just an observer, for the most
part, in the first game. That’s the biggest and most visible difference.

Mary Jane and her missions in Spider-Man 2 allow the story to proceed without causing a problem for the central protagonists

The best thing about going through the quests showcasing Mary Jane is that they never try to overpower the ongoing story itself.
</item 52>

<item 53>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
Are the NFL’s new decisions threatening the NBA’s Christmas Day dominance?

The enduring success and importance of Christmas Day games suggest that this 77-year-old tradition will continue for the foreseeable future. However, the NFL’s
recent decisions could threaten the NBA’s stronghold on Christmas. Traditionally, the NFL has avoided Christmas Day games that fall outside of their
broadcasting window. However, last year the NFL averaged 22.1 million viewers on Christmas Day games, and 2023 could be even bigger.

via Reuters REUTERS/Kai Pfaffenbach |

The NFL has lined up a mouth-watering slate for Christmas. Superstars like Patrick Mahomes, Brock Purdy and Jalen Hurts are all set to take the field on
Christmas. According to some estimations, the NFL’s total viewership during the festive period could outperform that of the NBA by almost 75 million viewers.
This creates a huge dilemma for the NBA, as traditionally they have maintained a firm grip on Christmas.
</item 53>

<item 54>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
It actually might be impossible to be angry while playing this game. Hearing the little Pikmin hum as they carry a huge peach (that they call a “mock bottom”)
across the map is enough to melt anyone’s heart. In fact, I was pretty sad when the game ended. I could command these little guys and my puppy friend to collect
things forever.

All told, the game is beautiful, and, thanks to its quasi real-world setting, it makes me see my own world differently — there’s something special to be found
everywhere, even in the tiniest corners. Maybe all my little trinkets go missing because a little guy needs it to return home. He can have it.

Even if you’ve never played a Pikmin game before, this game is good, and it’s the perfect place to start. (And then you can play all the rest of them, which
have been conveniently ported to the Switch!) —JL

Related Pikmin 4 will turn you into an obsessive collector

4. Super Mario Bros.
</item 54>

<item 55>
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
</item 55>

<item 56>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
New on Peacock

My Big Fat Greek Wedding 3

Where to watch: Available to stream on Peacock

Genre: Romantic comedy

Run time: 1h 32m

Director: Nia Vardalos

Cast: Nia Vardalos, John Corbett, Louis Mandylor

One of cinema’s most endearingly goofy families is back, in the most family-centric franchise this side of the Fast and Furious movies. It’s the first Greek
Wedding movie since 2016, which came nearly 15 years after the original smash hit. This time, star-writer Nia Vardalos takes over directorial duties, following
up her 2009 directorial debut I Hate Valentine’s Day.
</item 56>

<item 57>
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
</item 57>

<item 58>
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
</item 58>

<item 59>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Things get messy, fast.

Ginger Snaps doesn’t just do a great job filling in the werewolf canon. It’s a grisly body horror story placed onto an effective puberty allegory, with a
compelling central sister relationship. If you’ve ever watched something like Sam Raimi’s Spider-Man and thought, This is great and surprisingly gooey, but give
me stories like this about teen girls, then Ginger Snaps is for you.

The movie has amassed a dedicated cult following in the years since its release. You’re next up to join the ranks — see you at the next full moon! —Pete Volk

Oct. 3: Creepshow

Where to watch: Kanopy

The new Creepshow home video release — presented in vibrant 4K UHD Blu-ray — is the best way to revisit this horror anthology classic. You can see individual
bubbles in the foam of the ocean as it slowly drowns Ted Danson. This is why it made our list of the best Blu-rays of 2023.
</item 59>

<item 60>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
perform in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York The Charlie Brown balloon is inflated Getty Macy's Thanksgiving Day Parade
takes place in New York The Tom Turkey float is in place to start the parade Reuters

Later, US Presidents including George Washington, John Adams and James Madison called for days of thanks throughout their presidencies.

However, it was not until 1863, during the Civil War, that President Abraham Lincoln declared a national Thanksgiving Day would be held each November to be
celebrated by all of the country.

When is Thanksgiving?

Thanksgiving takes place each year on the fourth Thursday of November.

This year, Thanksgiving falls on 23 November.

Why do Americans celebrate it and what do they do?

Although Thanksgiving may originally have had religious significance, the day has become a mostly secular holiday.

Most Americans consider the holiday a day to gather and express their thanks through food, family, and football – with multiple NFL teams playing on the
holiday.

During some Thanksgiving celebrations, people write down what they are thankful for and then read aloud from the pieces of paper.
</item 60>

<item 61>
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
</item 61>

<item 62>
Thanksgiving 2023: What stores will be open on the holiday? (The Independent - Life and Style, 2023-11-06T10:40:17+00:00)
However, since Thanksgiving Day is a federal holiday in the US, some stores will be completely shut down on the holiday.

For example, both Target and Walmart announced permanent closures on the holiday in 2020, with the policy remaining in place ever since. The outbreak of the
pandemic had initially pushed these chains to close their doors on Thanksgiving, in order to limit crowding and spread out the shopping season.

However, that doesn’t mean that all grocery stores will remain closed on Thanksgiving Day. In fact, there are some retailers that you could make your way to on
the morning of the holiday, in preparation for your annual feast.

Once Thanksgiving Day comes to a close, many stores will be reopening on Friday. From there, shops be operating during their earlier or usual business hours, in
preparation for some of the biggest sales of the year.

Here are when stores open and close on Thanksgiving Day and Black Friday in the US.
</item 62>

<item 63>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
For fans of anyone who is wanting a big, immersive read who is usually daunted by a big, immersive book.

I’m halfway through Ed Park’s long-awaited second novel, and so far, it’s a funny, genre-busting saga that is deeply obsessed with Korean history. For fans of
anyone who is wanting a big, immersive read who is usually daunted by a big, immersive book. Anatomy of a Fall. I reviewed this courtroom thriller when it
premiered at New York Film Festival, and now you can catch it in select cities. A dark, twisty murder mystery that surrenders itself to a much richer set of
questions than your usual whodunit. The best thing in theaters at the moment! (And in general, I recommend going to the theater. Replace your screen time with
the biggest-possible-screen time.)

Crowdsourced

Here’s what the Installer community is into this week. I want to know what you’re into right now as well!
</item 63>

<item 64>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
"There is no evidence the Pilgrims had cranberries at the first Thanksgiving." — Brian Wick

They cite colonial settler John Josselyn, who wrote in 1672 that the cranberry is nothing but "a small trailing plant" and a humble vine "that grows over Salt
Marshes that are overgrown with moss."

Benjamin Eastwood, touted by Cox and Walker as one of the cranberry’s "greatest promoters," spoke only in humble terms of his beloved fruit.

He called the cranberry a "simple, insignificant-looking plant" and a "stunted barren thing."

Urann saw the cranberry differently. He saw a global industry crawling along the bogs of Massachusetts.

"After he set up cooking facilities at a packinghouse in Hanson, Massachusetts, he began to consider ways to extend the short selling season of the berries,"
Smithsonian Magazine reported in a 2013 history of cranberries.
</item 64>

<item 65>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
You don’t get the full gale force of this film, its pleasures and its overarching point, without Scorsese reaching back to his past work, and relying on viewers
to recognize his voice in the storytelling.

Killers of the Flower Moon

Killers of the Flower Moon is perhaps most closely related to The Aviator as a film that appears to be a recognizable, industry-friendly form of awards-season
prestige. It’s also a return to Scorsese’s core themes and characters. It’s another cast of avarice-fueled, violent white American dumbasses gaining ill-gotten
wealth and making the country incrementally worse. It’s again about those men failing up, consolidating power, and shading the country more evil.

Killers adapts a major literary work of historical true crime from a New Yorker writer. The book delves into an obscure but monstrous historical incident that
is a cosmic truth in miniature, an evil that speaks to the heart of the entire dark American project.
</item 65>

<item 66>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Without plot filling the film, we have time to just be present in this beautiful Pacific Northwest scene.

Reichardt’s genius is getting the audience giggling at the artists but never the art. For example, it’s funny to think that an artist dedicated a year of her
life to crocheting a jumpsuit. Except then, in Showing Up, you see the outfit and it’s beautiful — an intentional undermining of the punchline. A teacher smugly
opines on ceramics, but each piece he holds up is so lovingly crafted that they confidently speak for themselves.

This decision (rib artists, celebrate art) sets the tone. We humans are artifice, a bunch of contradictory masks that we put on to match the situation and the
crowd. But our creations — when we commit to a craft, whatever medium it may be — are an expression of our most vulnerable selves.
</item 66>

<item 67>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Peter’s plot involves a retelling of the Venom origin story, with beats that will be recognizable to those even passingly familiar with the Spider-Man mythos.
If Spider-Man 2 is a game of retellings, Peter’s story clings most closely to the canon. If you’ve seen Sam Raimi’s Spider-Man 3, you’ll know the gist of what
to expect when the symbiote finds its way to Peter. It isn’t until the late game that Peter’s story starts pushing more strongly against our canonical memories
and into something more unique to Insomniac.

Miles’ story takes more liberties. Hailey Cooper, Miles’ love interest from his solo game, returns here, taking more of an MJ-esque role and carving out her own
identity separate from Miles’. American Sign Language is featured heavily throughout Miles’ missions because of Hailey’s presence, feeling as natural and
integral to the story as anything from the canon.
</item 67>

<item 68>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
For a series ostensibly aimed at young children, it’s kind of wild just how scary “Northwest Mansion Mystery” gets, with taxidermy animals bleeding from their
mouths, flaming skeletal lumberjacks, and hapless partygoers being petrified into screaming wooden statues. It’s a blast, and a solid stand-alone episode to
introduce new audiences to the all the spooky (and “spoopy”) delights Gravity Falls has to offer. —TE

Oct. 9: The Scooby-Doo Project

Where to watch: YouTube

Scooby-Doo got extremely dark for a few years in the early 2000s, which also happened to be the best years of the series since its heyday in the 1970s. But
while movies like The Witch’s Ghost and Zombie Island are absolutely excellent (and still hold up), among the most interesting hidden gems of the series is The
Scooby-Doo Project.

Like its name implies, this was a parody of The Blair Witch Project that stars the Mystery Inc. gang.
</item 68>

<item 69>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game improves upon Star Wars Jedi: Fallen Order in every conceivable way, with a more entertaining, action-oriented start and a ton of aerial movements and
lightsaber stances that make you feel even more like a seasoned Jedi Knight. Quality-of-life improvements like fast travel make the game less frustrating to
play, while the new locales packed with hidden collectibles and upgrades make exploration more rewarding.

But what makes Jedi: Survivor truly special isn’t this crude matter, but its luminous heart. You feel it in the memorable characters you meet on your galactic
journey, be it the people you help or the friendships you forge and reconcile with. It’s in the classic, crowded cantina where you actually want to go check in
with the barkeep. It’s in the tactile, reverent way you craft your lightsaber. And it’s in the kinetic set-pieces that remind you of the serials Star Wars was
originally inspired by. At its best, you really can feel the Force around you. —CA

31.
</item 69>

<item 70>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
It manages to meditate on its themes without lingering, never letting its story falter (even as our hero languishes in his country tedium). No one is going to
be on the other side of an argument calling Hayao Miyazaki the GOAT (at least, nobody I care to talk to). But The Boy and the Heron shows that he is always game
to top himself, finding new ways to add layers to every part of his work. —ZM

6. Asteroid City

Director: Wes Anderson

Cast: Jason Schwartzman, Scarlett Johansson, Tom Hanks, and many more

Where to watch: Peacock, or for digital rental/purchase

To people who don’t know Wes Anderson’s work well, he’s a known quantity that’s easily replicated and parodied: If you’re watching one of his films, you’re
going to see a lot of fast-talking people responding with unemotive calm to extraordinary events, against a backdrop of meticulously designed pastel sets.
</item 70>

<item 71>
Every movie and show coming to Netflix in November (Polygon, 2023-11-01T12:00:00+00:00)
Even with Netflix’s recommendation algorithm serving you new movies, new TV shows, and original programming tailored to your viewing habits, the streaming
service’s firehose of content makes what’s coming and going difficult to parse.

It’s a great month for adult animation, with both the Scott Pilgrim animated show and Blue Eye Samurai hitting Netflix this month. Also, there’s the Squid Game
reality show — because right, that’s a thing — and a new season of The Crown. But this month, we’re highlighting The Social Network, with another new David
Fincher movie on its way to Netflix... but not for the reasons you probably think.

Editor’s Pick: The Social Network

Hey, did you know that there’s a popular fan theory that bestselling romantic comedy Red, White, and Royal Blue started off as fanfic of The Social Network?
Well, now you do!
</item 71>

<item 72>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And then I’d just wander, collecting ingredients, talking to Great Fairies, imagining the next adventure.

Tears of the Kingdom feels like someone holding my hands very close as they lean in to whisper, with eyes twinkling, “Can I tell you something?” The ride was
wild; I laughed, I cried. And I can’t wait for the next time, when it’s completely different. —M. Myers
</item 72>

<item 73>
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
</item 73>

<item 74>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
The length of the race can vary, with options ranging from a 5K to a half marathon, so you and your pals can take your pick at what you’d prefer.

For example, in New York City this year, one Turkey Trot is being held at the Flushing Meadows-Corona Park. During the race, which takes place on 25 November,
participants will be running for the Rolling Thunder organsiation, which is a non-profit “for mainstream athletes who are developmentally disabled or have other
special needs”.

At-home wine tasting

Typically, a night out at the bars with your friends can get a bit expensive, depending on which spots you go to. In a similar vein, a trip to a winery can rack
up a hefty bill, and it’s not the most enjoyable activity when it’s cold outside. With that in mind, your Friendsgiving plans could consist of hhosting your own
at-home wine tasting.
</item 74>

<item 75>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up. Their two stories are threaded together, allowing for randomized
encounters where Peter might show up while you’re playing as Miles (or vice versa), with the two of you tag-teaming a random criminal and slamming them into the
ground in what feels like the world’s least fair fight. And yes, they do the Spider-Man-pointing-at-Spider-Man meme in-game. And yes, it is charming the first
time (though maybe less so the second). The main story sometimes swaps Spider-Mans mid-mission, as in the dramatic opening sequence where Sandman coats the city
in dust as Peter and Miles rush to help firefighters and first responders, with eerie echoes of 9/11. Side missions often allow either Spider-Man to tackle
them, but the main story beats require one or the other, as each hero is allowed his full particularity as a singular Spider-Man.
</item 75>

<item 76>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Whether it’s the upside-down kiss, the death of Uncle Ben or Jefferson Davis, or simply the spider bite that starts it all, Spider-Man 2099 believes that
upholding these canon events, even the painful ones, is key to preserving the stability of each strand of reality. Miles disagrees, believing it is Spider-Man’s
job to resist the seemingly inevitable — to always do what’s right, not simply what’s preordained. The film ends with a promise of pushing back against
Spider-Man 2099, and with it, the established canon.

I was hungry for Spider-Man 2 to push back in a similar way — to treat the established story like Angela Carter repurposing “Little Red Riding Hood” to her
whims, like Michael Cunningham plumbing “Rumpelstiltskin” for a story about the desire to have a child, or like Helen Oyeyemi and her body of work.
</item 76>

<item 77>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Directed by Atlee (Mersal), Jawan features megastar Shah Rukh Khan (between this and Pathaan, he is truly back) and is basically “Robin Hood meets Charlie’s
Angels.”

Insidious: The Red Door

Where to watch: Available to stream on Netflix Saturday

Genre: Supernatural horror

Run time: 1h 47m

Director: Patrick Wilson

Cast: Ty Simpkins, Patrick Wilson, Rose Byrne

The fifth movie in the Insidious franchise is the directorial debut for star Patrick Wilson. It’s also a sequel to Insidious: Chapter 2, as the last two movies
in the franchise were prequels.

From our review:

As a director, Wilson isn’t as effortless a horror ringmaster as Wan or Whannell: He favors more actor-centric scares than wild imagery.
</item 77>

<item 78>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
MJ in Spider-Man 2 vs. MJ from Insomniac’s 2018 installment

While there are similarities between the character’s iterations in two titles, a lot of drastic differences are also present. Speaking of similar aspects, the
first game had a mission where Mary gets to use a taser to shock the guards. Well there’s no taser in Spider-Man 2, she’s got a stun gun now.

Then, there are moments of hiding and sneaking past the enemies. In the original game, there were missions like the one in Grand Central Station where MJ had to
stay hidden from a number of Mr. Negative’s demons to defuse a bomb. Similarly, in Spider-Man 2, MJ is seen hiding from the hunters during the ‘Wake Up’ quest.
But what’s actually changed?

Well, the very difference lies in the lack of MJ’s abilities in the first game and how she’s evolved in the second.
</item 78>

<item 79>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
The best deals of the year were once known to occur during Black Friday and Cyber Monday, which in 2023 take place on Friday, Nov. 24, and Monday, Nov. 27,
respectively. Not anymore!

In 2023, the best Black Friday deals kicked off on Nov. 17 at Amazon, Best Buy, Walmart, and other retailers. Instead of hosting all of the doorbuster deals on
one day right after Thanksgiving, retailers see the value in maximizing the amount of time you have to shop for products before Black Friday. And I’ve gotta
say, it’s quite nice to not feel rushed while shopping.

In addition to presenting you with the best board game deals and price drops on gaming monitors, plus deals on SSDs and microSD cards, there are some bits of
info and wisdom I’ve organized into sections below that might help you feel more informed as you begin to shop for the holidays.
</item 79>

<item 80>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
inflated Getty Macy's Thanksgiving Day Parade takes place in New York Sinclair's DINO balloon flies as the parade passes down 6th Avenue Reuters Macy's
Thanksgiving Day Parade takes place in New York An NYPD officer stands by AP Macy's Thanksgiving Day Parade takes place in New York The Charlie Brown balloon
flies in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York A marching band takes part in the parade Reuters Macy's Thanksgiving Day
Parade takes place in New York A balloon flies in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York A performer in the parade AP Macy's
Thanksgiving Day Parade takes place in New York The Ronald McDonald balloon flies in the parade AP Macy's Thanksgiving Day Parade takes place in New York A
clown performs in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York The Olaf balloon is inflated Getty Macy's Thanksgiving Day Parade
takes place in New York Flag wavers take part in the parade Reuters Macy's Thanksgiving Day Parade takes place in New York Clowns on roller blades perform in
the parade Reuters Macy's Thanksgiving Day Parade takes place in New York The Charlie Brown balloon is
</item 80>

<item 81>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Maybe Hollywood as a whole took away the wrong lesson (we’ve seen so many multiverse movies), but Into the Spider-Verse redefined genre staples.

The sequel continues to raise the bar. It’s a little busier than the first, pulling in more characters, more frantic visuals, more emotional throughlines, but
it’s still bold, daring, and unlike anything else in the superhero movie sphere.

As the characters bounce across the multiverse, the animation style shifts, with each character rooted in a different style. Spider-Gwen’s world is rendered
with watercolors, which shift according to the tone of her story. She gets a step up in this movie — a second chance for Gwen Stacy, whose previous iterations
across media have not ended well. Meanwhile, Spider-Punk, the brash counterculture rebel, is made up of collaged bits, and animated against the norm so he
stands out even more. Every frame of the movie is a visual feast, just bursting with lovingly rendered details.
</item 81>

<item 82>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Salesforce’s calculations of average order value were equally modest. Globally, average orders were up just 2% to $103 per “basket” while in the U.S. they were
up a paltry 1% to $119.

Mobile devices had a standout year: Adobe said that some $3.3 billion was spent over mobile devices on Thanksgiving, up 14% and an all-time record for the day.

Salesforce added that online traffic in general to e-commerce sites, which includes browsing, was up too, but again only in single digits of 4% globally and 6%
in the U.S.

The two are actively tracking sales for today, Black Friday, and for the whole of the “Cyber Weekend” — which not only kicks off holiday shopping but has a
particularly strong showing in online sales due to people traveling to be with family.
</item 82>

<item 83>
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
</item 83>

<item 84>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
Killers is a classic Scorsese Catholic reckoning. This time, the director is concerned with white supremacy and systemic racism, full of unsparing and punishing
conclusions and self recriminations in the wake of George Floyd’s death and the 2020 protests. (In a press conference on Oct. 16, Scorsese described the film as
“a story of complicity, a story of sin by omission.”)

Scorsese is expressing guilt and culpability as a beneficiary of this inequality. In the movie’s closing minutes, he literally puts himself squarely in the
frame. That’s a level of awareness that goes beyond the introverted morality plays he grappled with earlier in his career: It’s a mature framing of the
individual, and the responsibilities we have toward one another, on a societal scale.

In a charitable light, adding himself to the movie as the voice of its final reckoning is a bold statement of accountability.
</item 84>

<item 85>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
But fans see a lot of nuance within that formula, as Anderson’s voice (especially his sense of humor) develops from film to film.

In Asteroid City, his ridiculously meta story-within-a-story sci-fi film about an alien encounter, that voice hones in on the question of art and creativity —
who it’s for, what it brings the artist and the audience, why any form of recognition or acclaim is good enough for one creator while another strains to find
connection and resonance in their work. It’s the kind of film that moves so quickly, and with so little attempt to hold the audience’s hands and tell them what
to feel, that it takes some work to scratch the surface.

But it’s worth diving into the movie’s connections and themes, as a who’s who of actors — many from Anderson’s usual stable, and some debuting here — bounce off
each other, looking for meaning in an isolated desert setting.
</item 85>

<item 86>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The Holdovers is full of sudden twists, mostly backstory reveals suitable for a particularly startling stage play. But the real surprise is how personal and
specific it becomes, and excellent writing and acting help it dodge the expected parameters for this kind of story. Eventually, it settles into a three-hander
between Professor Hunham (Giamatti), his troubled adolescent student Angus (Dominic Sessa, in an intense star-making performance), and Mary (Da’Vine Joy
Randolph), the school’s head cook, an older Black woman mourning her son’s recent death in the military.

All three of these characters get room to develop and reveal themselves, and they’re all handled with sensitivity and real warmth that goes far beyond the usual
sentimental holiday feel-good fare. (If anything, this is a pretty dark story, and not in a laughable Bad Santa kind of way.) It’s a beautifully calibrated,
touching drama about starting over when there’s no other choice available. —TR

2.
</item 86>

<item 87>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I also do not know how Recreate made me completely OK with picking up these cute animals and flinging them into black holes, poison clouds, or freezing tundras.
The second the match starts in Party Animals, all those cute fluffy corgis, rabbits, kitties, and ducks become my enemies. I will beat them with a bat until
they can’t wake up anymore, and I won’t think twice about it. Party Animals may have made me a monster? I don’t know.

The Gang Beasts-esque wiggly physics mixed with the cute characters makes for a perfect party game of fluffy fighting. —Julia Lee

Related September games you might have missed

45.
</item 87>

<item 88>
A scientist reckons with climate grief (Yahoo News, 2023-12-24T13:06:02+00:00)
Months later, after returning “kicking and screaming” to the “quote-unquote real world,” Kalmus was planning a return trip to the Possibility Alliance over the
winter holidays.

He was still mulling why the Possibility Alliance’s “low energy” lifestyle had felt so meaningful and what was missing from modern life.

Ethan Hughes his goats out to

“Everything is too fast,” Kalmus said. “It’s obvious to a lot of people, but it’s a new revelation to me. There’s nothing more important in life than
relationships.”

This article was originally published on NBCNews.com
</item 88>

<item 89>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Happy Friday, Polygon readers! Each week, we round up the most notable releases to streaming and video rental, highlighting the biggest and best new movies for
you to watch at home.

This week’s biggest debut is Spider-Man: Across the Spider-Verse, which is now streaming on Netflix. That’s not all, as Insidious: The Red Door — the fifth
installment in the Insidious horror franchise — also arrives on the platform this week alongside Jawan, one of the biggest Indian action movies of the year.
There’s plenty more exciting releases this week too, with A Haunting in Venice now streaming on Hulu, the Italian superhero movie Freaks vs. the Reich on Prime
Video, plus the premiere of The Kill Room and Outlaw Johnny Black from director-star Michael Jai White on VOD.

Here’s everything new to watch this weekend!
</item 89>

<item 90>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade. Other Marvel characters have appeared on floats, but only
Spider-Man has been inflated to 80 feet and pulled through the Upper West Side. (That also makes him the only Marvel character to have his head horrifically
torn open by a tree branch.)

From his first comic book appearance, Spider-Man has been a reminder that life is hard and complicated, and being a superhero doesn’t preclude anyone from
experiencing ordinary frustrations, setbacks, and confusion. But no matter how Spider-Man’s Thanksgiving escapades turn out, they remind readers and viewers
that the holiday is about the hope of mutual connection, support, and nurturing. Even if the girl of your dreams is out of reach and the Green Goblin is on your
case, a table, some friends, and Aunt May’s rad turkey might just make everything better for a little while.
</item 90>

<item 91>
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
</item 91>

<item 92>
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
</item 92>

<item 93>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
gang. Scooby, Shaggy, Fred, Velma, and Daphne set off in the Mystery Machine to the remote woods of Casper County. The movie is filmed in the same documentary
style that The Blair Witch Project made iconic, and mostly inserts the gang into live-action locations like real woods or a real town where they interview
locals.

The project was originally created as a bumper to bookend segments of a 1999 Scooby-Doo marathon (just a few months after the movie it was based on was
released), but after Cartoon Network saw what the creators put together, it wisely decided to re-air the short segments end-to-end as a movie.

The Scooby-Doo Project not only stands alongside the original Blair Witch as an impressive and loving parody, but also as a similarly unnerving found-footage
horror movie.
</item 93>

<item 94>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Here’s everything new to watch this weekend!

New on Netflix

Spider-Man: Across the Spider-Verse

Where to watch: Available to stream on Netflix

Genre: Superhero action

Run time: 2h 20m

Director: Joaquim Dos Santos, Kemp Powers, Justin K. Thompson

Cast: Shameik Moore, Hailee Steinfeld, Oscar Isaac

The highly anticipated follow-up to 2018’s Spider-Man: Into the Spider-Verse sees Miles Morales facing off not only against a dimension-hopping nemesis in the
form of the Spot, but a whole multiverse of Spider-Mans, Spider-People, and even a Spider-Dinosaur as he attempts to save the day once again.

From our multiversal review:

Not every theme and plot and moment in Across the Spider-Verse lands, particularly with the other part of this story still most of a year away.
</item 94>

<item 95>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
You can even wear them as mourning jewelry.

This Pathfinder 2nd edition-compatible setting has been as enchantingly addictive as the fictional ichor that propelled Ourichor into the renaissance era that
the project is named after. While there are only two exquisitely illustrated supplements on creatures and equipment available currently, I recommend those with
a love of the unusual to keep an eye out for more in the years to come, such as the upcoming Paragons of Luminant Age that introduces NPCs and explores their
motives through the four moons.

Marvel Multiverse Role-playing Game

As a role-player, I’ve spent a lot of time looking for a good lightweight superhero RPG. I’ve tried quite a few but had yet to find one that really hit the mark
for me until I tried Marvel Multiverse Role-playing Game. I have to say, I was initially dubious about this game but it has blown me out of the water.
</item 95>

<item 96>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
But in the end, the theme of the Spider-Verse movies is shaping up to be a story about people trying to be bigger and bolder themselves, trying to reach beyond
what they’re told they’re capable of, and do more. It’s no wonder that every part of Across the Spider-Verse is an attempt to outdo the first movie. The idea of
growing, of surpassing and ignoring everyone else’s limits, is the heart of this series’ heroes and their individual journeys. It looks like the movies
themselves are designed to follow suit.

Jawan

Where to watch: Available to stream on Netflix

Genre: Action thriller

Run time: 2h 50m

Director: Atlee

Cast: Shah Rukh Khan, Nayanthara, Vijay Sethupathi

The biggest Indian movie of the year has landed on Netflix.
</item 96>

<item 97>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feelings of loneliness spike during the holidays, meaning that there’s a good chance you’ll feel even more like Peter Parker when late November rolls
around.

It’s what makes the Thanksgiving scene in the 2002 Spider-Man film so engaging. That whole movie is an exercise in heart-on-your-sleeve sweetness. Everyone
who’s seen it knows the Thanksgiving dinner rapidly descends into chaos, with Norman Osborn ominously sticking his fingers into Aunt May’s sweet-potato
casserole, figuring out Spider-Man’s secret identity, and delivering a grossly sexist diatribe to his son Harry, leaving Harry and Mary Jane at odds with each
other. Aunt May and Peter clearly wind up with a ton of leftovers after everyone else storms out.

But for Peter, who’s just lost his Uncle Ben and has been facing the initial trials of being Spider-Man, there’s a nice moment of personal respite at the
opening of that scene, where he walks into a room where he knows he’s loved, bearing an offering of cranberry sauce,.
</item 97>

<item 98>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros. Wonder is that the choice is one of “and,” not of “or.” The traditional and the topsy-turvy coexist. Across six worlds, the
creators of Wonder offer a menu of familiar stages that, should you like, can be prepared with extra spice — or paired with the family-friendly equivalent of
ayahuasca. That particular drug comparison isn’t flippant: At one point Toad licks the ol’ Wonder Seed, and suddenly he’s riding a dragon.

Wonder Seeds can add a splash of difficulty, but help is perpetually available in a fashion that’s considerate rather than patronizing. Gone are time limits.
Extra lives can be purchased at a low cost with the game’s abundant purple currency.
</item 98>

<item 99>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
3, Nimona, The Starling Girl, Thanksgiving, Guy Ritchie’s The Covenant, The Eight Mountains, The Roundup: No Way Out, The Royal Hotel, Red, White & Royal Blue,
Blue Jean, The Venture Bros.: Radiant Is the Blood of the Baboon Heart, Quiz Lady, Air, Elemental, Extraction 2, Fair Play, Metalocalypse: Army of the Doomstar,
A Haunting in Venice, Fast X, You Hurt My Feelings, The Super Mario Bros. Movie, No One Will Save You, Monster, The Pigeon Tunnel, The Caine Mutiny
Court-Martial, Ant-Man and the Wasp: Quantumania, American Fiction, Maestro, Saw X, Maaveeran, The Creator, The Blackening, The Marvels, Afire, Kandahar,
Crater, Dark Harvest, Ernest & Celestine: A Trip to Gibberitia, Indiana Jones and the Dial of Destiny

Top 50

50.
</item 99>

<item 100>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Even still, Halloween is an especially spooky time of year, and it warrants special attention and celebration.

For the past three years, Polygon has put together a Halloween countdown calendar, selecting 31 of our staff’s top horror-themed or Halloween-adjacent picks
across movies and TV throughout the month of October, all available to watch at home. We’ve loved doing it, so much so that we’re bringing it back again — this
time with a whole new batch of films and shows to choose from.

Every day for the month of October, we’ll add a new recommendation to this countdown and tell you where you can watch it. So curl up on the couch, dim the
lights, and grab some popcorn for a terrifying and entertaining marathon of horrific delights.

Oct. 1: Messiah of Evil

Where to watch: Prime Video, Shudder, Pluto TV, Plex

A undersung classic of ’70s cosmic horror, Willard Huyck and Gloria Katz’s Messiah of Evil is a surreal and nightmarish experience that more than deserves its
status as a cult horror classic.
</item 100>

<item 101>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Elizabeth comes with an open mind, ready to inhabit Gracie and fully understand her. And yet, across Todd Haynes’ May December, we see how nothing is as simple
as Elizabeth — or the audience — thinks. Gracie is always more than meets the eye: more emotional, more aware, more monstrous. And throughout the movie, Haynes
expertly teases out the two women’s mysteries as they each try to craft an identity around the other.

Haynes’ film certainly has callbacks to other, classic movies about selfhood. But in a way, May December feels most in line with something like The Rehearsal,
which also has a lot on its mind about how blurry the line between real life and performance can be, and particularly how traumatic it is to ask kids to behave
like adults. It’s something Melton’s Joe is tragically caught in the middle of, and something May December always has on its mind, even when it feels like it’s
about other things.
</item 101>

<item 102>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
After the game, Mintz wrote a well-reported story on how the Braves pulled off the improbable comeback, coming back from down four runs at one point, to win the
game, and deep in the article, wrote the following:

Kevin Pillar's young son, sporting a custom "Money Mike" headband, waddled over to his favorite center fielder for a fist bump. Third-string catcher Chadwick
Tromp strutted by Harris' locker offering a congratulatory "Mike is him!" All while Braves shortstop Orlando Arcia cackled emphatically about Harper's
misfortune, bellowing "ha-ha, atta-boy, Harper!" repeatedly as reporters circled the room.

As Mintz pointed out, he was not the only one to allude to the celebration from Arcia. The Washington Post's Chelsea Janes also wrote about it, saying that one
of Harris' teammates was yelling, "Atta boy Harper."
</item 102>

<item 103>
Watch great noir this Noirvember (Polygon, 2023-11-15T16:00:00+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

For some reason — blame the encroaching winter, post-Halloween boredom, or simple copycat syndrome, you be the judge — November has become a big month for
annual social-media-based collective challenges. From NaNoWriMo and NaPoWriMo to Movember and No-Shave November to, um, others, the extremely online crowd has
focused on November as a month for group events and group discussion.

For cinephiles, the fun one of the batch is Noirvember, a collective urge to watch and compare noir movies. Unlike most of these other challenges, Noirvember
doesn’t have an organizing website, a sponsor, a fundraising goal, or an established set of rules. (Though individual participants have certainly proposed
some.)
</item 103>

<item 104>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
With the recent release of Marvel’s Spider-Man 2, Insomniac has witnessed a huge appreciation from fans for delivering a memorable sequel. Not to mention the
epic portrayal of Peter Parker and Miles Morales fighting against some of the strongest villains. But then, there’s MJ as well who has made a comeback from the
first installment. And it’s her arc that has actually received an impressive elevation this time. Especially when considering the poorly received missions
featuring Mary Jane in the original game from 2018.

America’s Favorite Video Today

So what’s actually changed in 2023 that has created a vast difference? There are certain key reasons making Mary Jane in Spider-Man 2 a treat to watch. Not just
from the perspective of her relationship with Peter, but her own missions showcasing a different side this time. One can even call her the third unofficial
superhero in the latest PS5 exclusive.
</item 104>

<item 105>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I played Marvel’s Avengers, too, and this isn’t that. It might seem like it’s going to be at first, because Midnight Suns makes the grave error of introducing
Iron Man and Doctor Strange as its tutorial characters, and these two might just be the most irritating characters in the entire video game. (I have beaten the
game, so I am allowed to make this call.) You must press on and give Midnight Suns time to win you over. Because it has so, so much more to offer than it may
appear in its first few hours.

Picture the romance and humor of Fire Emblem: Three Houses, combined with the high-stakes tactical battles of XCOM 2 — that’s what Midnight Suns becomes in its
mid-game and endgame. It’s a card-based strategy game, and each hero has their own customizable deck. I started off favoring Captain Marvel, Magik, and Blade,
simply because their moves and hilarious dialogue kept me entertained, but I soon realized that every single character has something exciting or unexpected to
bring to the battlefront.
</item 105>

<item 106>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

Making a collaborative list of the year’s best movies usually feels like trying to form a committee to definitively rank apples and oranges. How do you account
for personal tastes? For access, when a given movie — er, fruit variety — is only available in certain markets at certain times? For the fact that apples and
oranges are just so qualitatively different that they don’t have a lot in common except juiciness and vitamin C content?

Fortunately, 2023 has its own peculiar answer, in the form of the Barbenheimer phenomenon.
</item 106>

<item 107>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
That isn’t necessarily a cause for concern, as long as you inform your significant other about the interworkings of your family dynamics.

“I think that we tend to be our best relational self when we’ve really done the work around understanding all of our past relationships,” Zar explained. “You
can tell your partner: ‘I don’t have a close relationship with my brother, and here’s why. Here are the intentional choices that I’ve made around it.’ Or you
can say: ‘Here’s my chosen family. These are the people who are important to me.’ Your significant other will see that you’ve been introspective and have
takeaways around how you’ve navigated your family’s origin.”

As long as you and your partner have discussed your relationship expectations - both before and during the holidays – introducing them to your family may deepen
your relationship and could be a step in the right direction.
</item 107>

<item 108>
Dear Disney: If you want to last another century, lay off the legacy (Polygon, 2023-12-12T16:01:00+00:00)
Whatever that Disney draw is, it’s different for every single person.

And because Disney fans have so many separate, individualized desires, it’s impossible for the company to focus on meeting every single one of them. Besides,
more often than not, even though people cry out for the good old days, what they’re really missing is the feeling of discovering something new — that first
viewing of a movie that will become a lasting favorite. Trying to check off all the items on a checklist that doesn’t even really describe what people want…
that doesn’t make good movies. It barely makes tolerable ones.

With 100 years of creative life under its belt, Walt Disney Studios has a lot to be proud of. But Mickey Mouse didn’t become a staple overnight. Before Mickey
was an icon, before the Disney Princess brand was even a thing, before Disney owned a million other entertainment companies, Disney filmmakers were trying
daring things, while making a lot of costly mistakes along the way.
</item 108>

<item 109>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
Thanksgiving Thursday, when stores in the U.S. are closed and many are spending time off work, has become the de facto start of the holiday shopping season both
for those looking to get bargains online and for online retailers to kick off holiday sales deals to meet that demand. But if there is a message from this
year’s Thanksgiving sales, it is that consumers are holding steady, but don’t hold your breath for a growth boom.

Adobe Analytics said that people in the U.S. on Thursday spent $5.6 billion online, which it calculates at an increase of just 5.5% on last year.

Salesforce, which also calculates sales based on data collected by its Commerce Cloud division, noted that globally, online sales reached $31.7 billion with its
U.S. tally at $7.5 billion — both up only 1%. Salesforce’s calculations of average order value were equally modest.
</item 109>

<item 110>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
However, when comparing the two festive traditions, which one holds more significance, or which tradition has garnered greater popularity?

How do NBA’s Christmas Day games compare to NFL’s Thanksgiving Day games?

ADVERTISEMENT Article continues below this ad

Both traditions hold a special place in the hearts of fans, creating an annual spectacle that goes beyond the typical sporting event. The NBA’s Christmas Day
games is a tradition which is even older than the NFL’s Super Bowl. The first Christmas Day game dates back to 1947, when the league featured three games as a
festive treat for basketball fans. Since then, the NBA Christmas Day has only grown in stature and significance. Last season, Christmas Day games averaged 4.27
viewers across all platforms. The significance of this tradition can be evaluated by the fact that these games attract about 200% more viewers than any other
regular season game.

USA Today via Reuters Credit: Kevin Jairaj-USA TODAY Sports

However, despite these impressive viewership numbers, the NFL’s Thanksgiving Day games eclipse them by a considerable margin.
</item 110>

<item 111>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Black Friday and Cyber Monday may be in the past, but some sales are still hanging around (although maybe not for long). For more leftover deals we recommend
across all categories, be sure to check out the rest of the Cyber Monday still available here.

Every month or so, we like to ask our staff about their favorite stuff — whether it’s pet toys, travel aids, kitchen gadgets, or straightforward tech. And the
results are usually very different, very interesting, and a lot of fun.

In celebration of the annual post-Thanksgiving sales, we looked through some of our recent “favorites” articles and found deals on a lot of the tech, kitchen
tools, travel aids, and pet toys we like. We thought we’d list a few in case you’ve read about them in the past and thought, “Well, that sort of sounds good,
but it’s a bit pricey.”
</item 111>

<item 112>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—CA

Related Viewfinder is puzzle game heaven

24. Humanity

Developer: tha

Where to play: PlayStation 4, PlayStation 5, and Windows PC

Humanity looks like a modern art project, recalls memories of early PlayStation oddity, and comes (in part) from the team behind game of the future Rez
Infinite. But its most impressive feat is the way it gradually shifts genres, starting as a classic puzzle game, then taking on tower defense and shoot-’em-up
traits as it evolves into an all-out war. Think Braveheart, with a shiba inu general leading a troop of faceless, brainless low-polygon figures against a group
of angry, lightsaber-wielding, even lower-polygon foes. It’s the kind of design subtlety that stays in its lane yet builds on you, and before you realize it,
ends very differently than it began. Much like humanity itself? —ML

23.
</item 112>

<item 113>
Jack Skellington turned legendary composer Danny Elfman into a weirdo rock star (Polygon, 2023-10-13T16:30:00+00:00)
The last person in the world who thought Danny Elfman would play Coachella was Danny Elfman.

But in 2022, the legendary composer behind projects like Batman, Spider-Man, The Simpsons, and countless Tim Burton films took the desert stage, shirtless and
ready to rip. Those who witnessed the spectacle of Elfman’s performance were blown away — “Nobody else even came close to bringing that level of chaotic
pageantry,” wrote Vulture at the time — while images of the roaring composer were quick to go viral on social media.

Most movie buffs knew Elfman as Burton’s bespectacled, goth-adjacent music pal.

Then, in 2022, most movie buffs did a double take. Wow, yes, that’s frickin’ Danny Elfman.
</item 113>

<item 114>
‘I see myself as a royal’: artist Vincent Namatjira on colonialism, satire and his great-grandfather’s legacy (The Guardian, 2023-10-16T14:00:44+00:00)
Photograph: Vincent Namatjira/Iwantja Arts, This Is No Fantasy

Many of Vincent’s portraits pay affectionate tribute to his heroes, including his artist father-in-law, Kunmanara (Jimmy) Pompey, Archie Roach, Nicky Winmar and
Eddie Koiki Mabo.

But he also takes aim at the rich, white and privileged – with status-puncturing irreverence. There’s his 2016 series Prime Ministers, which depicts the seven
Australian leaders of Namatjira’s lifetime mugging for the viewer with grey eyes and white teeth. Or 2018’s Vincent & Donald (Happy Birthday), in which
Namatjira and Trump share a birthday cake (both men were born on 14 June) alongside a bag of McDonald’s and a red hat that reads “Make APY Great Again”.

Vincent & Donald (Happy Birthday) (2018). The artist and the former US president share the same birthday.
</item 114>

<item 115>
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
</item 115>

<item 116>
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
</item 116>

<item 117>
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
</item 117>

<item 118>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
It’s an absolute miracle Scorsese and Schoonmaker manage to produce a masterpiece out of the chaotic pieces of this production process (again in post, with
ample voice-over). Everyone is letting loose, and to hear the actors and the director describe the shoot after the fact, it takes on something of a religious
quality, with Scorsese as the wrinkled shaman handing out the peyote.

What grounds it is the framing. Scorsese is telling us a familiar story we’ve come to expect from him, about criminals and the pleasure they take in committing
crimes and reaping the benefits. The brilliance is the way he mines filmgoers’ long relationship with his work, repurposing the style and tone of his gangster
classics and inserting it into the world of finance. As he’s done effectively since Casino, Scorsese weaponizes postmodernism, using viewers’ presumed existing
familiarity with his films as context.
</item 118>

<item 119>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Like many folk tales before they’re sterilized by pop culture, Pan’s Labyrinth is a fairy tale full of menace, danger, and horror — but also hope. It is both a
refuge from a turbulent time and an attempt to understand it, a parable that becomes timeless in its specificity with new meaning to discover every time it’s
revisited. Widely considered to be writer-director Guillermo del Toro’s magnum opus, it shows the director operating at the peak of his powers, with lavish
production design, evocative colors, and naturalistic performances juxtaposed with quiet, dangerous magic.

But what makes it a great film is astonishingly simple. Some movies endeavor to make sure you understand them. The best ones help you understand yourself. Pan’s
Labyrinth, in the end, wants to know what kind of person you are by the time the credits roll. —Joshua Rivera

Oct.
</item 119>

<item 120>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feeding friends and family is perhaps one of the most humane acts we can pursue. It’s less about the spirit of giving, and more about admitting that people
have innate, basic needs, like food and social comfort, and that those needs are best fulfilled when people work in tandem. Honestly, we should try to do it
more on every other day of the year: The number of people volunteering to help feed the homeless and families in need peaks around November and December, but
that energy needs to be carried through the preceding 10 months, too.

Spider-Man represents these needs, even though very few of us have to balance photojournalist work, a fraught dating life, and pummeling Dr. Octopus. Peter
Parker is often the most financially strapped among his Avengers buddies, and frequently the loneliest, too. Those are recognizable traits among many young
people, even those without radioactive-spider powers. When you’re growing up and trying to figure out the world, it’s easy to feel lost and isolated.
</item 120>

<item 121>
Jack Skellington turned legendary composer Danny Elfman into a weirdo rock star (Polygon, 2023-10-13T16:30:00+00:00)
In a flurry of post-show interviews, Elfman comes off as rejuvenated. While the show hasn’t realigned the trajectory of his career — he went on to score White
Noise for director Noah Baumbach and continues to tour with his symphonic works — it’s hard to imagine him shaking the moment in the spotlight. (This is where I
want to flag that earlier this year, a Rolling Stone report uncovered a 2018 sexual misconduct lawsuit filed against the composer, which he settled out of
court. Elfman has vehemently denied the accusations against him as “vicious and wholly false.” No additional accusations or investigations have come out in the
wake of the story, and Disney and his longtime collaborators continue to work with him.)

During the Coachella set, Elfman proclaimed that it was “my first time onstage as ‘myself’ in 27 years.”
</item 121>

<item 122>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
Where is it celebrated?

Thanksgiving is one of the the most important cultural holidays in America, however, Canada also has its own Thanksgiving Day, on the second Monday in October,
and Liberia celebrates Thanksgiving on the first Thursday of November.

What do people eat on Thanksgiving?

In America, turkeys are an integral part of Thanksgiving Day, with most dinners including the bird.

An estimated 46m turkeys are killed annually for the holiday, however, two turkeys are pardoned each year by the president.

But Americans who don’t eat meat or follow a vegan lifestyle don’t have to worry about missing out, as there are numerous vegan and vegetarian Thanksgiving
options.

Americans also indulge in Thanksgiving favourites such as yams topped with marshmallows, stuffing, cranberry sauce, cornbread, and pumpkin pie.
</item 122>

<item 123>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $8.95+ Amazon Mark-My-Time

Echo Dot Kids (fifth-gen) The animal-themed kids version of Amazon’s latest Echo Dot boasts all the same features as the regular model but comes equipped with a
selection of age-appropriate games. The Alexa speaker also comes with a one-year subscription to Amazon Kids Plus (which houses a large assortment of
audiobooks) and a two-year accident protection plan.

Price: $27.99 Amazon Best Buy Target

Shadows in the Forest Shadows in the Forest is a cute tabletop game you can play in the dark, a la flashlight tag. Anywhere from two to seven players can join
in on this asymmetrical game, which is easy enough to play for the whole family. One player uses the lantern to search for the other players’ Shadowling
characters, encouraging the group to work together.

Price: $31.99 Amazon Legacy Toys

A Very Spidey Christmas Remember that brief gag from Spider-Man: Into the Spider-Verse about Spider-Man having a Christmas album? No?
</item 123>

<item 124>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
As with the DualSense deal above, this discount applies to various colors. Typically, we see the gamepad retail between $50 and $60 depending on the colorway.
The Series X/S controller doesn't have the DualSense's advanced haptics and requires AA batteries for power by default — we recommend grabbing a rechargeable
set — but some will always find its shape and asymmetrical joysticks more comfortable. It's also simpler to set up and use on PC.

PS5 + Marvel’s Spider-Man 2 bundle

If you or someone you love hasn’t gotten their hands on a PS5 yet, a new Black Friday bundle pairs the $500 console with the new (and critically acclaimed)
Spider-Man 2 game for no extra cost. The PS5 remains one of the best gaming consoles you can get right now, and we found the open-world game to be even better
than its predecessor in our review. In it, you can swap between playing as Peter Parker and Miles Morales, and it includes expanded combat mechanics.
</item 124>

<item 125>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
But he makes great use of expressive close-ups (often of himself) and shallow focus, with a few creepy It Follows-like shots of blurry figures approaching from
the distance, and a terrifically claustrophobic scene inside an MRI machine. Dalton’s college story, meanwhile, occasionally borders on campus-prank zaniness:
It includes what can only be described as a puke ghost, and there’s one amusing use of the horror movie cliche about the haunted little kid who makes terrifying
drawings of the ghouls only he can see. (Naturally, that kid grows up to become a star pupil in an insufferable freshman art class.)
</item 125>

<item 126>
Super Mario Bros. Wonder is a perfect end for the Switch (Polygon, 2023-10-18T13:00:00+00:00)
When we award the Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth
fitting into your schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .

But, if you’re curious about the “Wonder” — if you’re not too precious about video game tradition — you can find within each Wonder stage a Wonder Seed, a
Mario-sized ball of botany that morphs the environment into something indeed quite wonderful. Like a musical number.

To choose wonder is to flood the atmosphere with lava-lamp plasma, send gravity into convulsions, or transform your hero into any variety of creatures — or even
inanimate objects. As my stoned college roommate once postulated while ripping an apple bong: “You always see the scenery, but have you ever wanted to be the
scenery?” Reader, he dreamt so we could live. For a moment, Mario gets to be the background.

The brilliance of Super Mario Bros.
</item 126>

<item 127>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The game is utterly devoted to giving the players the feeling of playing a hero in the Marvel universe with tons of cool powers and power categories based on
key Marvel heroes like Spider-Man and the Hulk. The system is easy, streamlined, and really carries the four-color comic book flavor. Probably one of the
coolest aspects of the game is that while there is an exhaustive list of Marvel heroes and villains at the back of the book, you can create your own hero with
their own power set and use that “bestiary” of heroic and villainous figures as allies and enemies in your own heroic adventures. For those of us who’ve always
wanted to make their own X-Gene Mutant, Spirit of Vengeance, or Spidersona, this is a must-have book that will bring hours of enjoyment.

Masks of the Masks

Superhero comics, for all their many flaws, remain my life’s great passion.
</item 127>

<item 128>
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
</item 128>

<item 129>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
Preacher: Cassidy

Preacher, the comic book by Garth Ennis and Steve Dillon — and its subsequent TV adaptation from Sam Catlin, Evan Goldberg, and Seth Rogen — starts with the
basic assumption that God is real, and has walked out on the job. A lot of things are fair game at that point, namely angels, demons, and the like, but it’s
still a shock when you meet Cassidy. A brawling, hard-drinking Irishman that’s already a load of fun when you meet him, Cassidy shoots up the power rankings
when he sinks his teeth into a poor sap, because he’s a vampire.

Spider-Man: The Animated Series: Morbius

Hands down the ballsiest Spidey villain to adapt in a cartoon for children that censors wouldn’t even let use the words “sinister” or “kill,” Morbius — the
Living Vampire — frankly had no business being in a Saturday morning lineup.
</item 129>

<item 130>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
This creates a huge dilemma for the NBA, as traditionally they have maintained a firm grip on Christmas.

However, it still remains to be seen whether the NFL pursues Christmas Day games in the future. The NFL’s top executives have stated that they won’t schedule
games on Christmas if the holiday falls outside their regular broadcasting window. But, enough of the negative stuff, let’s shift our attention to the positive
aspects.

ADVERTISEMENT Article continues below this ad

What does the NBA have in store for Christmas?

As Christmas arrives, so do the NBA’s Christmas Day games, a tradition that predates even the Super Bowl. This year’s Christmas Day slate is loaded, with games
taking place in New York, Los Angeles and Miami. NBA superstars like LeBron, Steph, Giannis, Luka, Jokic, Durant, and many others are scheduled to take the
court later tonight. The NBA strategically plans matchups featuring elite teams and players, as these games are broadcasted to over 200 countries and translated
into more than 50 languages.
</item 130>

<item 131>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The spotted white beagle and his adolescent cohort – Charlie Brown, Marcie, Peppermint Patty, and many more – have always transferred easily from a panel on the
page to an animation frame, and this official adaptation has a trademark mix of wry humour, flights of fantasy, and heartwarming camaraderie. Happiness is
Holiday Traditions is a bonus special to close off the third season of the series, and it will stay true to the rule that helps make Peanuts endure: no adults
are seen or heard. Also on Apple TV+: The trailer for Family Plan (December 15), an action-comedy feature where Mark Wahlberg plays a former master assassin who
left the trade and secretly built a new life in the American suburbs as a cheerful husband and father, is goofy as all heck. The question is whether it’s
ludicrous fun or just sappy shenanigans?
</item 131>

<item 132>
Will Smith speaks to crowd about ‘tumultuous’ relationship with Jada Pinkett Smith (The Independent - Life and Style, 2023-10-19T16:16:20+00:00)
Speaking to the crowd, Will said that Jada’s positive relationship with Zampino allowed all three of his children the chance to grow up together.

“Can you show up and love somebody for the rest of your life, even when you don’t agree with them?” he asked. “Jada is the best friend I have ever had on this
planet and I am going to show up for her and support her for the rest of my life.”

This isn’t the first time that Will has opened up about his relationship, as it’s continued to make headlines. Earlier this week, he appeared to mock the
publicity storm surrounding him and Jada in a video titled “Official statement” shared on Instagram. “So, here’s the thing. My opinion is... uh…” the actor
said, before sneezing into the crook of his arm. As he sneezed, the video comically zoomed out to show several different landscapes including lakes and
mountains.
</item 132>

<item 133>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
While the winter holidays are still weeks away, you could use your Friendsgiving to host your annual gift exchanges.

For example, many friend groups in the US have opted for the budget-friendly activity of Secret Santa, where each person is randomly assigned someone to give a
gift to. During the exchange, you then reveal to your pal that you’re their “secret Santa,” before giving them their present.
</item 133>

<item 134>
Cranberries: A Thanksgiving Staple With a Rich History and Unique Biology (Scitechdaily | Science Space And Technology News 2017, 2023-11-21T20:46:17+00:00)
Analyzing the cranberry’s genome can indicate when it diverged evolutionarily from some of its relatives, such as the blueberry, lingonberry, and huckleberry.
Understanding how modern species evolved can teach plant scientists about how different traits are inherited, and how to effectively breed for them in the
future.

Cranberries and Thanksgiving

Cranberries’ close association with Thanksgiving was simply a practical matter at first. Fresh cranberries are ready to harvest from mid-September through
mid-November, so Thanksgiving falls within that perfect window for eating them.

Cranberry sauce was first loosely described in accounts from the American colonies in the 1600s and appeared in a cookbook for the first time in 1796. The
berries’ tart flavor, which comes from high levels of several types of acids, makes them more than twice as acidic as most other edible fruits, so they add a
welcome zing to a meal full of blander foods like turkey and potatoes.
</item 134>

<item 135>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
(It’s up.) Figuring out how to get there is another matter.

Even in games that prominently feature it, climbing is often functional, at best — whether it’s Link refusing to acknowledge handholds are a thing or Nathan
Drake snapping to ledges with a level of magnetism only thought possible at CERN.

Jusant is the first and only game I’ve played that gets it — that sees the inherent grace in the sport and portrays it on the screen, not as a means of getting
somewhere, but as the reason to go there in the first place. —Ari Notis

8. Marvel’s Spider-Man 2

Developer: Insomniac Games

Where to play: PlayStation 5

Marvel’s Spider-Man 2 builds on the successes of the first game, both narratively and in its immensely satisfying gameplay. The game’s story takes a familiar
Spider-Man narrative — that of friends turned foes — and adds new twists, building out compelling villains (and demanding ones) in the process.
</item 135>

<item 136>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This year, we have the Avengers of rhythm games, Theatrhythm Final Bar Line, and Paranormasight: The Seven Mysteries of Honjo, an excellent riff on the visual
novel penned by a beloved storyteller — whose best series has never appeared in the U.S.

What should you know about Paranormasight before you play? Well, ideally nothing. Why else would I be eating up my word count?

But if you insist: It’s a mystery — and a horror mystery at that. You travel to 1980s Japan, specifically the Tokyo neighborhood of Honjo, located not so far
from the modern Tokyo Skytree. It’s hard to imagine that modern landmark ever towering alongside these streets, which are filled with shadows and lethal curses.

If you have even a passing interest in urban legends, spooky folklore, cults, and deadly rituals, or you’ve enjoyed series like Zero Escape and Danganronpa,
Paranormasight is an easy recommendation.
</item 136>

<item 137>
Thanksgiving 2023: What stores will be open on the holiday? (The Independent - Life and Style, 2023-11-06T10:40:17+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

On Thursday 23 November, Americans will be hard at work to prepare their Thanksgiving dinner, with foods on the menus ranging from a roasted turkey to a green
bean casserole.

Aside from the dishes served in the lavish feast, which can vary based on families’ cultures and traditions, Thanksgiving is also the annual holiday for people
to commemorate all that they’re grateful for.

In the midst of planning the big meal, there’s also a huge range of ingredients that need to be purchased at your local grocery store.
</item 137>

<item 138>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 138>

<item 139>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The Quiet Year

Em Friedman, associate professor of English at Auburn University and Polygon contributor

Look, The Quiet Year appeared not once but twice on last year’s roundup, I know. Jay Dragon praised its elegance and Keerthi Sridharan noted the way their game
group used it as a prologue (as Friends at the Table and The Adventure Zone have popularized), and it’s a standard early on in my TTPRG class. But for me it was
the standout game of this year because after running it for my niece (then 4) and nephew (8), my nephew asked that I run “the skulls game” for his entire class.
While not intended for a dozen grade schoolers, it turns out the mechanics of The Quiet Year — which ensure everyone gets to have their turn unimpeded by the
commentary of others, ritualizes dissent and discussion, as well as having a glorious sheet of blank paper to draw the zombie chicken monster friend of your
dreams — turned out to be a perfect framework to imagine how to work together.
</item 139>

<item 140>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
MEET THE AMERICAN WHO RODE WASHINGTON ACROSS THE DELAWARE ON CHRISTMAS, SAILOR-SOLDIER JOHN GLOVER

Each stanza of Longfellow's poem ends with "peace on Earth, good will to men."

Modern readers living in a post-women's rights world shouldn't take offense at the "good will to men."

The poem takes the reader on a journey from how the bells herald the mirth in the traditions surrounding Christmas.

One, it's referring to mankind — humanity — not specifically the male gender. And two, it's based on the King James translation of the Bible, of Luke 2:14:
"Glory to God in the highest, and on earth, peace, good will toward men."

The poem takes the reader on a journey from how the bells herald the mirth in the traditions surrounding Christmas: "Their old, familiar carols play/And wild
and sweet."
</item 140>

<item 141>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Beleaguered movie theaters got a boost this year from film fans who made an event out of seeing two radically different movies back-to-back: a slyly satirical
movie about a living fashion toy, and a heavy, grim historical drama about the father of the atomic bomb. While Barbie and Oppenheimer do have a clear theme in
common, they’re still radically different movies. But the way they collectively dominated the 2023 box office and the cultural discussion is a strong reminder
that regardless of tone or topic, a great story, told passionately, stands out. Cinephiles can be drawn to just about any movie in any genre, if it’s well
crafted and engaging, no matter what kind of fruit it is.

Here at Polygon, we have pretty eclectic collective tastes: Some of us are hungriest for action, horror, epic fantasy, or challenging science fiction, while
some of us prefer complicated drama or dark neo-noir, and others are drawn to musicals, comedy, animated adventures, and other lighter fare.

Our best-of-the-year list reflects that range.
</item 141>

<item 142>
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
</item 142>

<item 143>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
The Macy's Thanksgiving Day Parade takes place in New York City

The day is also celebrated with the annual Macy’s Thanksgiving Day Parade in New York City.

The world’s largest Thanksgiving parade includes giant balloons of cartoons that float above the city sky, as well as marching bands and dancers.

Following Thanksgiving, the month-long shopping for the winter holidays begins, with Black Friday kicking off the season.

Why is Thanksgiving controversial?

Although many Americans view Thanksgiving as a beloved holiday, it is viewed by many who have abandoned the holiday as a erroneous celebration of what was
actually the conquest of Native Americans and Native American lands. The celebration has become controversial, as Thanksgiving has a contentious history that
goes far beyond when the first feast was held.

In addition to a holiday steeped with cultural appropriation, the period of history in America is frequently white-washed, which leads some Americans to ignore
the holiday, or, to instead observe a National day of Mourning.

Where is it celebrated?
</item 143>

<item 144>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 144>

<item 145>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Every frame of the movie is a visual feast, just bursting with lovingly rendered details.

With a bigger cast and higher stakes, Across the Spider-Verse wasn’t going to finish its story in just one movie. It ends on a huge cliffhanger, but all the
pieces are in place for one hell of a trilogy finale. —PR

7. The Boy and the Heron

Director: Hayao Miyazaki

Cast: Soma Santoki, Masaki Suda, Ko Shibasaki

Where to watch: Theaters

Texture is essential to Hayao Miyazaki’s work. Sometimes the most visceral memories of his movies are the ways liquids glob or glide, while wood flecks flint
and flake in tiny explosions. Famously, even his still shots contain some motion, often featuring the slightest of movements that make the world feel more full
— more real.
</item 145>

<item 146>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
“People are paid shit now so there’s no middle class any more so they desperately need these Black Friday sales in order to get all the Christmas gifts for
their kids, otherwise they can’t afford them. So then you have the very few at the top sitting in their mansions watching all the rats fighting over these
crumbs, and there’s something really sick about that, that everyone’s been reduced to fighting for televisions and electronics because the only way they can
afford them is on this one sale day, while the few at the top get richer and richer.” Horror, the genre – even among films built on flimsier precepts than
Thanksgiving – has a long history of reflecting the tumult and anxieties of the wider culture in which they were created.
</item 146>

<item 147>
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
</item 147>

<item 148>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
Despite Thanksgiving Day’s heavy baggage (like Australia Day, many in the US have increasingly questioned the holiday’s ties to colonial aggression), the film’s
key creative breakthrough for Roth and Rendell came from something decidedly more contemporary: watching online “trample videos” from Black Friday shopping
sales, traditionally held the day after Thanksgiving, that started proliferating on social media around a decade ago with news reports and clips of shoppers in
a consumerist frenzy. “These Black Friday sales, they were never a thing when I was a kid. But now I know they’re even in Australia, they’re everywhere,” says
Roth, who saw fertile horror territory in the holiday’s materialistic shift. “The whole idea of Thanksgiving is you’re supposed to be thankful for what you have
and for your health, but then you just go out and kill your neighbour for a waffle iron.”
</item 148>

<item 149>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
You’ll never be bored, even if you want a change from standard platform jumping.

I also have to say that this might be the best Mario and friends have ever looked, and that includes recent 3D titles like Odyssey. There is just so much detail
packed into every level and character. From the determined face Mario makes when he runs around, to the little flames that sprout from your feet every time you
jump.

Wonder’s map is also surprisingly engaging. In the beginning, I wasn’t sure if the ability to freely roam around added all that much. But as I progressed, I
found a number of secret nooks and crannies that wouldn’t have fit if the game was locked to a handful of paths. And with Wonder Flowers giving Nintendo the
freedom to mix and match mechanics and enemies, there’s just so much to see.

Don't let Wiggler beat you. Screenshot by Sam Rutherford/Engadget

Nintendo even managed to address a gripe I had about the pacing of previous 2D Marios.
</item 149>

<item 150>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Aunt May has just gotten out of the hospital, and even noted jerk “Flash” Thompson has given Peter hell for how awful he’s been acting.

Peter, attempting to make things right, opts to cook the Thanksgiving meal all by himself, but mostly succeeds in ruining the kitchen. No worries — Gwen Stacy
and her father, along with a recuperating Aunt May and her doctor, all help out, and the episode concludes with a pleasant dinner. There are no big turns or
twists, aside from Aunt May revealing that she’s publishing a cookbook. It’s just simple, earned solace in a life marked by chaos. Peter even gets a kiss from
Gwen on his porch, a sequence conducted with a John Hughes sense of satisfying romantic flair.

Various Spider-Man comics have also dabbled in seeing what Thanksgiving looks like when you’re young and arachnid-themed, but real life has associated
Spider-Man with the holiday, too. Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade.
</item 150>

<item 151>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 151>

<item 152>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Sure, everyone in that room is trying to hold things together. Mary Jane wants to impress Norman, Harry wants to impress Norman and Mary Jane, Peter loves Mary
Jane but doesn’t dare hurt Harry, and Aunt May is finishing what’s presumably a dope turkey, in an attempt to care for all of them.

It’s the trying that counts: Life can be hard, weird, and cruel, but while sitting down for a meal with our nearest and dearest, maybe for at least a little
while, we won’t need to have it all figured out.

Not all Spider-Man Thanksgiving dinners end up falling apart, and some succeed in reminding Peter that he isn’t alone. The first season of The Spectacular
Spider-Man ends with a bang: One of Peter’s closest pals, Eddie Brock, has become Venom, and has threatened everyone Peter holds dear. This comes just after
Peter himself was infected by the symbiote, and went through the now-iconic throes of pushing everyone away.
</item 152>

<item 153>
Every movie and show coming to Netflix in November (Polygon, 2023-11-01T12:00:00+00:00)
Well, now you do!

I could talk about how with each passing year, David Fincher’s Mark Zuckerberg biopic grows increasingly more relevant, as Facebook’s (excuse me, Meta’s) grip
on the internet becomes stronger, but that’s been done to the death. Instead, I’m going to praise both Jesse Eisenberg and Andrew Garfield for their electric
performances and their zinging chemistry. Come for the Facebook and Mark Zuckerberg origin story, stay for the tale of doomed friendship (and maybe write a
fanfic about it?).

Also, this is a great November movie because of the autumnal shots of Harvard and the Winklevoss twins rowing. Impeccable vibes to fuel the dark academia
aesthetic TikTok videos.

Available Now

Slayaway Camp 2: Netflix & Kill (Netflix Games)

From Netflix: Leave no survivors. In this sequel, you’re Skullface, a killer stuck inside a retro horror movie catalog — solve puzzles, stalk victims and get
stabby.
</item 153>

<item 154>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 154>

<item 155>
Cranberries: A Thanksgiving Staple With a Rich History and Unique Biology (Scitechdaily | Science Space And Technology News 2017, 2023-11-21T20:46:17+00:00)
In recent decades, the cranberry industry has branched out into juices, snacks, and other products in pursuit of year-round markets. But for many people,
Thanksgiving is still the time when they’re most likely to see cranberries in some form on the menu.

Written by Serina DeSalvio, Ph.D. Candidate in Genetics and Genomics, Texas A&M University.

Adapted from an article originally published in The Conversation.
</item 155>

<item 156>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
Plucky little cranberries have grown for millennia amid sandy soils and short summers of southeastern Massachusetts and Cape Cod.

The Pilgrims explored and then settled this same area in 1620 — and celebrated the first Thanksgiving the following year.

"When the Pilgrims first set foot on Cape Cod, even before they saw Plymouth Rock, they may have well stepped on the American cranberry," Richard S. Cox and
Jacob Walker write in their book, "Massachusetts Cranberry Culture: A History from Bog to Table."

Their 2012 book is a romantic ode to the quirks of New England history, geography and culture — and of its low-growing fruit.

MEET THE AMERICAN WHO GAVE THE NATION OUR THANKSGIVING ORIGIN STORY: PILGRIM EDWARD WINSLOW

It "seems doubtful," however, that the Pilgrims even noticed the cranberries.

"For all its tasty charms, the cranberry is hardly the sort to attract attention," Cox and Walker say in their book.
</item 156>

<item 157>
Thanksgiving 2023: What stores will be open on the holiday? (The Independent - Life and Style, 2023-11-06T10:40:17+00:00)
Walmart’s usual hours are from 6am to 11pm every day, but opening times on Black Friday are based on stores’ locations.

Target

The beloved retail store will also be closed on Thanksgiving Day before reopening the next day for Black Friday. Hours of operation for the day after
Thanksgiving vary based on the store’s location.

Trader Joe’s

Stores will be closed on 23 November in observance of the federal holiday. Trader Joe’s stores will reopen on Black Friday, with hours of operation depending on
each store.

Wegmans

While Wegamans will be open on Thanksgiving, hours of operation are limited. For example, one Wegmans store in Brooklyn, New York, will be closed at 4pm,
instead of at 11pm like it usually does. Opening and closing times for Wegmans can vary based on the location of the store.

Although most Wegmans stores are expected to reopen at 6am on Black Friday, specific opening and closing times vary for each location.
</item 157>

<item 158>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
‘Let the love of learning rule humanity’

Marcus Libby Urann was born on Oct. 3, 1873, to Marcus M. and Chestina Urann in Sullivan, Maine, a tiny Downeast town on Bar Harbor.

MEET THE AMERICAN WHO FOUNDED THE AMERICAN LEGION, THEODORE ROOSEVELT, JR., PRIVILEGED TO FIGHT AND TO SERVE

He described himself as a "bookworm" in one letter. He attended the University of Maine, where he became an undergraduate scholar of great renown and great
vision.

He was apparently aware of the gift of his intellect at a young age. He was also raised to believe, or grew to believe by college, that those born with great
gifts were also born with great responsibility to the nation.

He founded a society of elite students at the University of Maine to charge the school's best and brightest with using their intellect for the wider good.
</item 158>

<item 159>
Should you introduce your partner to your family during the holidays? Relationship experts weigh in (The Independent - Life and Style,
2023-12-12T16:02:44+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

If you’re in the midst of a new relationship this holiday season, you may be faced with the opportunity to introduce your significant other to your family.
However, it’s likely you’ve found yourself mulling over an array of reasons why the holidays may not be the right time for such an introduction.

The holiday season is often perceived as the most wonderful time of year, but that’s not necessarily the case for everyone.
</item 159>

<item 160>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
New on AMC Plus

Sympathy for the Devil

Where to watch: Available to stream on AMC Plus

Genre: Psychological thriller

Run time: 1h 30m

Director: Yuval Adler

Cast: Nicolas Cage, Joel Kinnaman

A largely two-person movie that sounds a bit like Collateral, Sympathy for the Devil stars Nicolas Cage as a passenger who holds a driver (Joel Kinnaman)
hostage on a long car trip.

New to rent

Paw Patrol: The Mighty Movie

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Action adventure

Run time: 1h 35m

Director: Cal Brunker

Cast: Mckenna Grace, Taraji P. Henson, Marsai Martin

The Paw Patrol is back — this sequel to the first movie sees the pup get superpowers in their quest to stop Mayor Humdinger from destroying Adventure City.
</item 160>

<item 161>
Why do Americans celebrate Thanksgiving? (The Independent - Life and Style, 2023-11-11T09:04:08+00:00)
What is Thanksgiving and where did it come from?

Thanksgiving is a national holiday in the United States celebrated every fourth Thursday in November.

The annual feast is in honour of the “first” Thanksgivings in America, in 1619 in Virginia, and in 1621, when colonists in Plymouth, Massachusetts, later known
as the Pilgrims, allegedly shared a meal with the Wampanoag Indians, who were native to the land.

The later feast was in honour of the help the Pilgrims received from the Native Americans in cultivating crops and surviving their first harsh winter and it
lasted three days.

Macy's Thanksgiving Day Parade takes place in New York Show all 15 1 / 15 Macy's Thanksgiving Day Parade takes place in New York Macy's Thanksgiving Day Parade
takes place in New York Performers walk in front of Macy's Tom Turkey float in the Thanksgiving Day Parade in New York AP Macy's Thanksgiving Day Parade takes
place in New York The Ronald McDonald balloon is inflated Getty Macy's Thanksgiving Day Parade takes place in New York Sinclair's DINO balloon flies as the
</item 161>

<item 162>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
ADVERTISEMENT Article continues below this ad

The Milwaukee Bucks and the New York Knicks get the festive proceedings underway at Madison Square Garden. Furthermore, the Warriors are scheduled to face the
reigning champions, the Denver Nuggets. Apart from these two intriguing matchups, the league has also scheduled Lakers vs Celtics, Heat vs Sixers, and Suns vs
Mavs for Christmas. With only a few hours left until the tip-off, fans can kick back and enjoy the NBA with friends and family on the joyous occasion that is
Christmas.

Watch this Story: Chris Paul annihilates Scott Foster after the controversial call, ‘Don’t use a tech to get your point across’
</item 162>

<item 163>
How to tackle Black Friday shopping like a boss (Polygon, 2023-11-12T15:00:00+00:00)
However, it likely won’t be the last opportunity for you to save. As someone who’s been covering deals for The Verge and Polygon for years, I’m shocked by how
often I see these low prices, often spoken of as if they’re a flash in the pan, extending through much of December. That said, it’s more likely that price cuts
on products you want can go by unnoticed unless you’re tracking deals yourself.

Track deals yourself

We love to tell you about great deals. But there’s a limit to the kind of products that we write about, and the ones that we see. If you’re not comfortable
leaving it up to the chance that we’re going to tell you about price cuts on the products you really want, you have the power to track deals with relative ease.

If you only shop on Amazon, CamelCamelCamel remains one of the best tools for tracking price changes and history for products.
</item 163>

<item 164>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Evans’ mesmerizing Apostle deliberately starts in roughly the same place as the classic 1973 suspense thriller The Wicker Man, with a lone man heading to a
remote Welsh island after getting a letter suggesting his sister is being held against her will there by a dangerous cult. Worming his way into the community by
pretending to be a convert, Thomas (Dan Stevens, even more feral and intense than he is in The Guest or Beauty and the Beast) inevitably discovers a lot of
nasty work going on on the island.

Evans charts his own course with Apostle, veering far from the Wicker Man mold and into much bloodier territory. But he takes advantage of some of the same
ideas: the ominous isolation of the island, the close-knit secrecy of its community, the predatory ideas that have flourished there under charismatic
leadership. Stevens is particularly terrific in this movie, lunging from one scene to the next like a humanoid wolf who can barely contain his bloodlust.
(Thomas has plenty of closely held secrets of his own.)
</item 164>

<item 165>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Yep — along with everything else, Poor Things is also goth Barbie.

Adapted from a cult novel by the eccentric Scottish writer, illustrator, and typesetter Alasdair Gray, Poor Things reworks Frankenstein to explore themes of
feminism, sex, and social rot. Lanthimos doubles down on the baroque stylings of The Favourite to create an astonishingly visually dense film composed of
outlandish costumes, lavish sets, and fantastical painted backgrounds, often shot through woozy fish-eye lenses. It’s also, surprisingly, one of the year’s most
hilarious movies, in no small part thanks to Mark Ruffalo’s game campery and McNamara’s cleverly twisted syntax. But the movie is Stone’s. Her performance is
fearless, frank, funny, and intensely physical.
</item 165>

<item 166>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
It's known today as Phi Kappa Phi, a nationwide honor society of the nation's best students.

"An analysis of the men in my class convinced me that some of our brightest men were in danger of contributing less to society … than their ability justified."
— Marcus Urann

"Under the leadership of student Marcus L. Urann, who created the bylaws and constitution for the organization, the group formed the Lambda Sigma Eta Society,"
Phi Kappa Phi states today — recognizing Urann, more than 125 years later, as the father of the program while a student.

"Upon Urann's graduation, the school's president Abram Harris led the way for promoting the Society."

His society was renamed Phi Kappa Phi in 1900, from the letters of the Greek words forming its motto, Philosophía Krateítõ Phõtôn – "Let the love of learning
rule humanity."
</item 166>

<item 167>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Marvel built its comic book revolution on the back of one idea: rendering colorful superheroes as relatable. In the mid 20th century, DC do-gooders were
essentially square-jawed Sunday school teachers, which let Marvel corner the market on heroes with human depth and fragility. The Fantastic Four were vulnerable
to insecurity and in-fighting. The X-Men represented the cost of bigotry on a wide scale.

But Spider-Man represented this new wave best. Consumed by youthful everyman angst and desperate to find balance in his life, Spider-Man is broadly sympathetic.
We identify with his struggles and his little glimmers of connection and triumph — which makes him the perfect superhero for Thanksgiving. And Spider-Man
writers know it.

Thanksgiving has a complicated history, tied to the roots of American colonialism, and more recently processed through a lens of joyful capitalism. But feeding
friends and family is perhaps one of the most humane acts we can pursue.
</item 167>

<item 168>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Or, to give a more mass media example, like Star Wars: Visions, which gives creative leeway to a variety of animators and storytellers to play with the very
basics of what makes Star Wars Star Wars.

Spider-Man 2 doesn’t go quite this far, but where it does go is still satisfyingly slant. Wrinkles to critical characters and plot points will keep even
seasoned Spider-fans on their toes. Moreover, it plays like a dream, with smart additions to combat that enhance the power fantasy of being Spider-Man. Each
Spider-Man now has a full arsenal of special moves and gadgets that complement one another, making even the most basic combat encounter feel like a
choreographed ballet of kicks, thwips, and zaps. The game is beautifully rendered, taking full advantage of the newest PlayStation, with such detailed textures
on each unlockable suit that you’d swear they were real, and ray-traced window after ray-traced window in a loving rendition of New York.
</item 168>

<item 169>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
But how?

Compared to the lack of interactivity in 2018’s Spider-Man, MJ is now capable of tackling the enemies around her. In the first title, all she could do was to
move from one point to the other. Now, she’s able to do more than that – make pretty good and lethal moves. To be precise, the devs have given MJ a little
firepower, if not in too much capacity. Now, she’s got weapons instead of being clueless in moments of being vulnerable against armed enemies. Yes, she hasn’t
got any superpowers, but she’s got other means to help herself out.

Due to such involvement, players have now got a reason to be more invested into a given mission focusing on MJ. It wasn’t the case at all taking into
consideration her previous iteration in Insomniac’s original game. Mary Jane can now handle the circumstances in her own manner, thus breaking free from the
linear approach of just trying to hide and escape.
</item 169>

<item 170>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
One can even call her the third unofficial superhero in the latest PS5 exclusive.

A refreshing take on Mary Jane’s stealth missions makes her a strong character in Marvel’s Spider-Man 2

ADVERTISEMENT Article continues below this ad

In the first title, stepping into MJ’s shoes was a great concept, but the devs somehow couldn’t execute the plan flawlessly. As a result, missions featuring her
as a playable character were heavily criticized by most of the fans. There was nothing too special about those quests whatsoever.

Now, looking at Mary Jane in Marvel’s Spider-Man 2, there’s a very clear difference one can make out. In short, it feels comparing night and day. Being a
journalist at The Daily Bugle, her character is bound to go places in order to investigate mysteries. The first game had such situations, but the sequel
improved on them. It gives MJ a lot more strength instead of being someone who always needs to be rescued in the last moment. But how?
</item 170>

<item 171>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct. 20 on PlayStation 5. The game was reviewed using a pre-release download code provided by Sony Interactive
Entertainment. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 171>

<item 172>
Are NBA Christmas Day Games a Better Tradition Than NFL Thanksgiving Day Games? (Essentially Sports, 2023-12-25T21:27:33+00:00)
This season, NFL’s Thanksgiving Day games created history. Across all the three games, the NFL recorded an average viewership of 34.1 million. These figures
surpassed last year’s record viewership of 33.6 million. Furthermore, the combined unduplicated audience for all three games reached 133 million, marking the
second-highest total audience on Thanksgiving, surpassed only by last year’s numbers.

These figures paint a pretty one-sided picture, but the choice is much more nuanced. Comparing the NBA Christmas Day Games and NFL Thanksgiving Day Games comes
down to personal preference. Each tradition holds its own significance, adding to the diverse fabric of American sports culture. Whether one prefers the slam
dunks and three-pointers of the NBA or the hard-hitting action on the football field, both traditions offer a festive and entertaining way to celebrate holidays
with family and friends.

Are the NFL’s new decisions threatening the NBA’s Christmas Day dominance?
</item 172>

<item 173>
Adobe: Thanksgiving US online sales nudge up to $5.6B; Salesforce: $31.7B spent globally (TechCrunch, 2023-11-24T15:43:51+00:00)
As a bellwether for the rest of the holiday period — traditionally the biggest period for retail sales in the year — the flat sales speak to another tough year
for online retailers.

Adobe Analytics is predicting $37.2 billion in online spend for the full five days, up just 5.4% year on year and accounting for 16.8% of all holiday spend. And
Black Friday will see $9.6 billion in sales, up roughly the same, 5.7%, versus figures last year. (The published figures in 2022 were $9.13 billion.) Salesforce
has not provided forecasts.

For some context on today’s Thanksgiving figures, last year’s published figures from Adobe were $5.29 billion, which actually represents an increase of just
under 4%. (It’s likely Adobe Analytics readjusted its final figures for last year, which is why we see a higher percentage of growth.)
</item 173>

<item 174>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
I vividly remember telling friends how exciting and debauched the movie was, and their response surprised me: “Clearly you haven’t seen Possessor.”

That night, I rectified this, and dear readers: They were right. As disturbing and mystifying as I found the world of Infinity Pool, Possessor was all that and
more. And I haven’t been able to get it out of my brain since. Which is… fitting, considering the movie.

Andrea Riseborough (Mandy, To Leslie) plays an elite corporate assassin who is able to inhabit other people’s bodies, getting closer to her victims by posing as
people already in their lives. It’s a haunting premise, and one Possessor takes full advantage of, both in the moments of action and in the assassin’s
contemplation about what her identity truly even is.

Possessor is an unforgettable entry into the psychological horror canon, and it brings a little sci-fi into your Halloween celebrations. Don’t miss it. —PV

Oct.
</item 174>

<item 175>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The clever folks behind Spider-Man got around the strict content standards of their network with a loophole that might be even creepier than how vampires
normally feed: by giving him little suckers on the palms of his hands that drain victims of “plasma.”

Hilariously, a creative application of vampirism would be how the show would later adapt another villain normally too violent for kids TV: Carnage, a serial
killing symbiote who now “drained” his victims’ “life force” instead of cutting them to bits.

Spider-Man: Across the Spider-Verse: Miguel O’Hara

Miguel O’Hara, the Spider-Man of 2099, is one of Spider-Man: Across the Spider-Verse’s big enigmas. Comics readers will know plenty about his whole deal, but
the movie doesn’t really explain much — except for a brief scene where he’s shown to have fangs, and an offhand reference that he is kind of a vampire? Sure,
he’s a jerk, but he’s still kind of cool.
</item 175>

<item 176>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
However, you don’t need to have a big meal to celebrate your Friendsgiving, as there are many ways to change up your usual plans this year.

Here’s a list of activities that you could do for Friendsgiving that aren’t the typical sit-down dinner.

Shopping at local holiday markets

(Getty Images)

While Christmas is still over a month away, many cities in the US already have their holiday-themed markets up and running. And since Friendsgiving isn’t
necessarily held on the Thanksgiving holiday, why not use it as an opportunity to check out some new shops?

For example, in New York City, Bank of America is currently hosting its annual Winter Village at Bryant Park in Manhattan. At the beloved New York City spot,
there’s a wide variety of food vendors, so you and your friends can take your pick at what you want for dinner and dessert.
</item 176>

<item 177>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
And I’m slightly disappointed the adorable penguins from the movie didn’t make an appearance somewhere in Wonder’s ice levels.

Have you ever seen a Boo this big? Screenshot by Sam Rutherford/Engadget

But on the whole, Super Mario Bros. Wonder is a marvelous game. Its art and animations have a level of polish that’s practically unmatched by rival titles, and
the addition of Wonder Seeds subverts your expectations and keeps this 40-year franchise feeling new and innovative. In a lot of ways, Wonder reminds me of my
favorite 2D Mario game: Super Mario World. While I wish it didn’t take more than 10 years for Nintendo to create a proper sequel to its last mainline
platformer, if that’s what it takes to get a game like this, I’m happy to sit and wonder what’s next for Mario.
</item 177>

<item 178>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game also sheds its predecessor’s odious Spider-Cop bits in favor of establishing a deeper connection between the Spider-Mans and their city, giving the
game room to breathe while further immersing you in its heroes’ worlds and struggles.

And then there’s the gameplay. For my money, there are few experiences more enjoyable in gaming than swinging around New York City with Spider-Man. It was fun
in the early 2000s, and it’s still fun now. And with a bigger map to explore (and wings to fly, if you so choose to use them), there’s basically no limit to the
fun you can get up to. The deployment of two protagonists is seamless — Peter and Miles play differently, bringing their own stories and desires to the table —
and switching between them is effortless. It’s also the rare open-world game that doesn’t feel bloated with missions and side quests, instead leaving you
wanting more Spider adventures. —PV

7.
</item 178>

<item 179>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
There’s so much going on in this patter-filled, joke-a-second comedy that it feels like 2023’s Everything Everywhere All at Once, right down to the big life
messages smuggled into all the goofery. It’s a high-speed joke-fest that doesn’t take Barbie any more seriously than she deserves — but does pay solemn homage
to all the ways, positive and negative, that Barbie fandom makes people feel. —TR

8. Spider-Man: Across the Spider-Verse

Directors: Joaquim Dos Santos, Kemp Powers, Justin K. Thompson

Cast: Shameik Moore, Hailee Steinfeld, Daniel Kaluuya

Where to watch: Netflix, or for digital rental/purchase

2018’s Spider-Man: Into the Spider-Verse changed the game for superhero movies and animated movies. It raised the bar for what a Spider-Man story could be, and
inspired animators to push the boundaries of what their movies could look like.
</item 179>

<item 180>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
‘Everything in life is what you do for others'

Marcus L. Libby died on April 1, 1963 in Hanson, Massachusetts, where he rests in a family plot in Fernhill Cemetery.

"I do believe that anyone can do anything that he really desires to accomplish," Urann wrote as a young man 1924, explaining the history of Phi Kappa Phi.

He lived by that example throughout his life.

"A recognized giant of the cranberry industry," The Boston Globe wrote in his April 4 obituary, dubbing Urann the "Cranberry King."

"He bought his first cranberry bog on [Cape Cod] in 1906. During the next 30 years, he built his bog holding into a complex throughout southeastern
Massachusetts."
</item 180>

<item 181>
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
</item 181>

<item 182>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This is a story, broken into pieces, we learn. One that ended badly before. One that will likely end badly again. Will you still put it together?

Alan Wake 2 is full of words but few are in order. It is set in places of confused geography, full of people who don’t quite belong, in rooms that might be
different each time you enter them. Alan Wake 2 is wrong, and you must make it right, if you can.

Remedy Entertainment’s assured masterpiece is less about stories and more about dreams — the way they can slip from frightening to absurd at a moment’s notice,
about how we can get lost in them, learning from our experiences or succumbing to insecurities. How video games can mimic their shape, or lack thereof.

It is about repetition, and the way we find meaning in stories and people and places by returning to them over and over, wondering if we changed or they did.
</item 182>

<item 183>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
‘BEST HOMEMADE’ THANKSGIVING TURKEY GRAVY THE WHOLE FAMILY WILL LOVE: TRY THE RECIPE

The group soon found advocates at Pennsylvania State College (now University) and the University of Tennessee, before spreading nationally and internationally.

Phi Kappa Phi chapters are found at more than 325 campuses in the U.S. and at schools as far away as the Philippines.

It remains true to Urann's mission to "engage the community of scholars in service to others."

"An analysis … of the men in my class convinced me that some of our brightest men were in danger of contributing less to society, to the university and to the
state, than their ability justified us in expecting," Urann wrote of his endeavor in 1924.

"I wanted the ability of the high-rank man to be made most useful to society; also, I was looking for something which would be an inspiration to all students to
work for high rank and I believed that uniting those men who were interested would be helpful."
</item 183>

<item 184>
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
</item 184>

<item 185>
Super Mario Bros. Wonder review: The joy of pure imagination (Engadget, 2023-10-20T14:11:08+00:00)
The friendly little flowers scattered across each level will even shout words of encouragement or funny quips as you run by. But the impressive part is that,
even in a relatively straightforward platformer like this, there’s a sense of community that makes this world feel more lived in than a lot of epic RPGs.

You’ll find a number of familiar baddies along with some new foes across an incredible range of environments and levels. Wonder features six main worlds each
with a distinctive theme. But within those, you’ll still run into reimagined haunted houses, pirate ships, underwater stages and more. One twist for this game
is the addition of badges, which are earned by completing specific levels and some may even be required to find secrets or reveal alternate exits. Some allow
you to jump farther or float, while others make extra coins appear. There are even protective badges, like the one that automatically saves you if you fall into
lava or poison.
</item 185>

<item 186>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The Boy and the Heron, for all its fantastical realms and magical happenings, follows the same ethos, constantly grounding itself in the feel of Miyazaki’s
style and knack for characters drawn into strange worlds. This time it’s 11-year-old Mahito, who’s bored and miserable after moving to the country following his
mother’s death in a World War II bombing. His grief has a touch familiar to those who have lived with it: bland and isolating. But the touch of Miyazaki’s work
is always deeper, and it’s not too long before an errant heron proves the veil between Mahito and his more vivid dream world is much thinner than he knew.

But no matter which side of the fantastic we’re on, The Boy and the Heron makes the texture of the world feel enthralling. Little details — a bandage loosening
in water or a granny’s gait — weave together, building a world that feels at once like anything Studio Ghibli has made and wholly its own.
</item 186>

<item 187>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Julia Lee

Related September games you might have missed

45. The Talos Principle 2

Developer: Croteam

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Like its predecessor, The Talos Principle 2 tackles grand science fiction ideas, particularly about what it means to be human — a theme thoroughly explored in
this installment of the series set in a post-human society of AI-powered robots that are carrying on human culture and civilization. Also like its predecessor,
The Talos Principle 2 is replete with philosophical commentary and references to famous artists and thinkers. My favorite is a riff on Werner Herzog’s famous
quote about birds: “The enormity of their flat brain. The enormity of their stupidity is just overwhelming.”

But if you’re like me, you’re playing the game because you’re an absolute freak for light refraction, gravity, and geospatial puzzles.
</item 187>

<item 188>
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
</item 188>

<item 189>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Viewfinder

Developer: Sad Owl Studios

Where to play: PlayStation 5 and Windows PC

At the heart of Viewfinder is a magic trick that never gets old: You take a photo of the environment and paste that perspective into the game world to create a
bridge or reveal a needed trinket. The experience of seeing reality distorted by your hands so easily is nearly on the level of thinking with Portals for the
first time. You’ll ponder a solution for minutes, sure it’s impossible and that the developers must have made a mistake, before you’re struck by a eureka moment
like a lightning bolt.

The game’s lesson on perspective extends to its narrative, which, much like the photos you use to manipulate the world, contains multitudes. Though it’s told in
fairly typical video game-y audio monologues that you uncover from the game’s trippy environments, the journey is powerful and topical. Just as differing
perspectives can allow for unique solutions, they can also obscure truths that lead us to deny the reality that’s right in front of us.
</item 189>

<item 190>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
But they have only a brief autumn harvest from late September to early November and a short shelf life.

Fresh cranberries were known only in a few areas of the nation that possess the right combination of sandy soil, long summers days and long winter dormancy.

SEN. MARSHA BLACKBURN ON THANKSGIVING BLESSINGS, INCLUDING FAMILY, FOOD, COUNTRY: ‘TIME TO EXPRESS GRATITUDE’

Urann turned this hyper-local fruit into an international industry — and changed the flavor of gratitude in the United States.

"Marcus Urann was very influential in expanding the cranberry market," Brian Wick, executive director of Massachusetts Cranberries, told Fox News Digital.

"And that influence is still felt today."

His influence is also felt today far from the soil and of the cranberry bog — in the halls of American academia.

‘Let the love of learning rule humanity’

Marcus Libby Urann was born on Oct.
</item 190>

<item 191>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
Advertisement

That idea gives the film its raucous opening, what might be the most horribly enjoyable 13 minutes of a film all year – a sick and clever movement that launches
the film’s action amid the craze of a Black Friday sale. In the great tradition of seasonal horror classics, the move lets Roth critique the gross
commercialisation of the holiday, tap into our era’s increasingly stoked class divisions, and evoke the horror genre’s rich legacy: the hordes of rampaging
shoppers rushing the shopping mall feel like a direct nod to George Romero’s classic anti-capitalist screed, Dawn of the Dead (1978). Gina Gershon and Patrick
Dempsey in Thanksgiving. “I love Dawn of the Dead, zombies running the mall, and very much in line with Romero’s views on consumerism run amok. That’s what it’s
all about. There’s a real darkness underneath it and it’s not just people’s greed that’s behind [the frenzy of these] Black Friday sales,” says Roth.
</item 191>

<item 192>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Outlaw Johnny Black

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Satirical Western

Run time: 2h 10m

Director: Michael Jai White

Cast: Michael Jai White, Anika Noni Rose, Erica Ash

Michael Jai White’s long-awaited follow-up to Black Dynamite is finally here: a “West-ploitation” movie about an outlaw who pretends to be a preacher and
settles in a new troubled town. The star and director spoke to us at length about the movie and the long road it took to get here.
</item 192>

<item 193>
Christmas proves that love triumphs over hate — even amid war, suffering, tragedy and turmoil (FOX News - Lifestyle, 2023-12-23T14:20:43+00:00)
Read this article for free! Plus get unlimited access to thousands of articles, videos and more with your free account! Please enter a valid email address. By
entering your email, you are agreeing to Fox News Terms of Service and Privacy Policy , which includes our Notice of Financial Incentive . To access the
content, check your email and follow the instructions provided.

How can there be "Joy To the World" when there is so much sorrow on Earth?

How can there be thoughts of sleigh bells jingling, chestnuts roasting on an open fire or Jack Frost nipping at our noses when war rages in Israel and Ukraine,
and deep hatred of God's chosen people continues seething in our nation's streets?

Henry Wadsworth Longfellow, one of America's greatest poets, thought the same exactly 160 years ago.
</item 193>

<item 194>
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
</item 194>

<item 195>
From a Turkey trot to a movie marathon, Friendsgiving celebrations that aren’t a sit-down dinner (The Independent - Life and Style, 2023-11-17T16:20:48+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

As Thanksgiving fast approaches, Americans are in the midst of writing their menus and buying the ingredients for their lavish feasts. And although it’s a day
filled with food and family, there is another popular tradition that’s held around the holiday: Friendsgiving.

Every year, Thanksgiving is celebrated on the fourth Thursday of the month, with the holiday falling on 23 November this year.
</item 195>

<item 196>
Dropout’s dropping CollegeHumor on its 5th anniversary — here’s why and what the future holds (Polygon, 2023-09-26T17:35:00+00:00)
If you have a sober eye and look around at the entertainment landscape at other places that are able to celebrate improv and celebrate spontaneous comedy,
whether on Game Changer or Make Some Noise and things that push the envelope and play with the form — or even, one of my favorite things to do with Dimension 20
is taking improv comedians, who their entire creative life has been around following game, comedic beats, very in that UCB sketch structure, and let them open
their narrative wings and really dip into storytelling in a way they often don’t get an opportunity to do on stage. So on the one hand, yes, very much impostor
syndrome, and Oh, something that nice can’t be true. And then on the other hand, I do recognize the rare air we are breathing with having a space like this, so
that’s really wonderful.

I wasn’t completely certain that you’d slipped some stealth reveals into the announcement video, but I figured it was pretty likely. Which of them are you most
looking forward to?
</item 196>

<item 197>
Meet the American who made cranberries a Turkey Day tradition, Marcus Urann, farmer with can-do spirit (FOX News - Lifestyle, 2023-11-23T08:50:55+00:00)
Urann himself became an attorney in Boston after graduation. But in 1906, he decided to give it up to buy cranberry bogs in and around Cape Cod and Plymouth.

'Simple, insignificant-looking plant’

Pilgrim Edward Winslow provided our only contemporary account of the first Thanksgiving. He mentions only fowl and deer, and "our harvest being gotten in."

The harvest certainly included corn, scholars believe.

The rest of the "harvest" upon which they feasted is unknown.

"But there is no evidence the Pilgrims had cranberries at the first Thanksgiving," said Wick of Massachusetts Cranberries, despite the fact they are one of the
few fruits native to North America that grow in the northern United States.

It might have just been overlooked — as authors Cox and Walker suspect.

"There is no evidence the Pilgrims had cranberries at the first Thanksgiving."
</item 197>

<item 198>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
You play as both the yassified Peter Parker from Spider-Man Remastered and Miles Morales from his eponymous debut in 2020, switching between the two at your
leisure with all the speed afforded by the PlayStation 5’s SSD.

In fact, speed is one of the primary improvements on display in the first PS5-exclusive Spider-Man game. New to the series are web wings, which allow the
Spider-Mans to fly through the city, gliding over rooftops and gaining speed from wind tunnels without needing to rely on buildings, bridges, or other anchors
for web-slinging. (They’re especially useful when crossing the East River into the newly added Brooklyn and Queens.) Web-swinging is faster now as well,
enhancing that ineffable feeling of being Spider-Man as you glide through New York with ease. Whether you’re playing as Miles or Peter, traversing the three
available boroughs is an undeniable joy — so much so that I found myself using fast travel less frequently than in the previous two games, because movement felt
that much more fluid.
</item 198>

<item 199>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 199>

<item 200>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Wingwomen

Where to watch: Available to stream on Netflix

Genre: Action

Run time: 1h 56m

Director: Mélanie Laurent

Cast: Mélanie Laurent, Adèle Exarchopoulos, Isabelle Adjani

Mélanie Laurent (Inglourious Basterds) is both behind and in front of the camera in this action comedy about women thieves on the run looking to pull off one
last job.

New on Hulu

A Haunting in Venice

Where to watch: Available to stream on Hulu

Genre: Horror mystery

Run time: 1h 43m

Director: Kenneth Branagh

Cast: Kenneth Branagh, Michelle Yeoh, Jamie Dornan

Kenneth Branagh’s Poirot adaptations have generally been a fun time, even when they have problems (looking at you, Death on the Nile).
</item 200>
=== END ITEM id=87ad2d7a5d4cff71 ===
