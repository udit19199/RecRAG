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

=== ITEM id=7f7924af7a4168df ===
Gold sentences and facts:
Sentence 0: Doe's story was adapted into the 1971 book "The Exorcist" by William Peter Blatty, which was then made into the 1973 movie starring Ellen Burstyn and Linda Blair.
  Fact 0.0: Doe's story was adapted into the 1971 book The Exorcist.
  Fact 0.1: William Peter Blatty wrote the 1971 book The Exorcist.
  Fact 0.2: The 1971 book The Exorcist was made into the 1973 movie.
  Fact 0.3: The 1973 movie starred Ellen Burstyn.
  Fact 0.4: The 1973 movie starred Linda Blair.
Sentence 1: Clive Barker’s 1987 directorial debut adapts his 1986 novella The Hellbound Heart to tell the story of Larry (Andrew Robinson) and Julia Cotton (Clare Higgins).
  Fact 1.0: Clive Barker's 1987 film is his directorial debut.
  Fact 1.1: Clive Barker's 1987 directorial debut adapts the 1986 novella The Hellbound Heart.
  Fact 1.2: Clive Barker wrote the 1986 novella The Hellbound Heart.
  Fact 1.3: The 1987 film tells the story of Larry, played by Andrew Robinson.
  Fact 1.4: The 1987 film tells the story of Julia Cotton, played by Clare Higgins.

Retrieved items:
<item 1>
Every movie and show coming to Netflix in November (Polygon, 2023-11-01T12:00:00+00:00)
Even with Netflix’s recommendation algorithm serving you new movies, new TV shows, and original programming tailored to your viewing habits, the streaming
service’s firehose of content makes what’s coming and going difficult to parse.

It’s a great month for adult animation, with both the Scott Pilgrim animated show and Blue Eye Samurai hitting Netflix this month. Also, there’s the Squid Game
reality show — because right, that’s a thing — and a new season of The Crown. But this month, we’re highlighting The Social Network, with another new David
Fincher movie on its way to Netflix... but not for the reasons you probably think.

Editor’s Pick: The Social Network

Hey, did you know that there’s a popular fan theory that bestselling romantic comedy Red, White, and Royal Blue started off as fanfic of The Social Network?
Well, now you do!
</item 1>

<item 2>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
The eight-episode series, produced by Reeves and overseen by Agents of SHIELD writer-producer Lauren LeFranc, is meant as a lead-in for The Batman Part II, so
even though it’s currently undated, expect it before the movie hits.

Arkham Asylum

The actual title for the second of Reeves’ two HBO Max The Batman spinoffs hasn’t been revealed yet, but this one is meant to be a prequel to the movie.
Previously planned as a series about the workings of the Gotham police department, the series mutated in the development stage, and Boardwalk Empire creator
Terence Winter, originally in charge of the series, departed the project. Reeves has described this series as an origin story for characters seen in Arkham in
The Batman, with more of a horror movie or “haunted house” feel. The Staircase’s Antonio Campos is now the showrunner for the series.
</item 2>

<item 3>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Thankfully, their helpful hitchhiker companion Baby knows just the place they can get help: the Firefly mansion, where her family lives. From there, things
devolve into a host of horrific stage plays, cursed experiments, and gruesome murders.

The family at its center, whom Rob Zombie went on to make two more movies about, is repulsive and absolutely horrible, but still zany enough to be truly
unsettling in a way that few horror movies can be. House of 1000 Corpses is a grisly, grotesque film that captures all the grime of the ’70s movies that
inspired it. But what really makes it worth watching is the way it balances silliness and terror, doling each out in proportional quantities until you can’t
figure out if you should laugh or scream. Instead, you just end up doing both. —AG

Oct. 30: Thirst

Where to watch: Peacock

Park Chan-wook has never missed.
</item 3>

<item 4>
Dear Disney: If you want to last another century, lay off the legacy (Polygon, 2023-12-12T16:01:00+00:00)
At least, they will until they get tired of the diminished returns. The live-action remakes might make a lot of money in the short run, but all they’re really
doing is reiterating what Disney has done in the past, without meaningfully adding to the original movies’ legacy.

Remember the Disney sequel era? When Disney pumped out cheap direct-to-home-video titles based on every beloved Disney movie from The Fox and the Hound to The
Lion King? Disney tries not to. After John Lasseter took over as Disney’s chief creative officer in 2006, he canned the whole DTV department a year later,
reportedly denouncing the way cheaply made sequels diminished the Disney brand. Even though Disney loves to celebrate its past, the studio rarely references
this era.

Even with a much higher budget and flashier visuals, the live-action remake fad Disney has been riding for the past decade is still contributing to the feeling
of nostalgia oversaturation.
</item 4>

<item 5>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Can you enjoy Five Nights at Freddy’s if you haven’t played the games?

At a Blumhouse panel for the recent New York Comic Con, producer Jason Blum explained that he thinks a lot of adaptations — books, comics, and games alike —
falter when creators try to simultaneously please hardcore fans and remain accessible to new audiences. According to Blum, his company finally cracked Five
Nights at Freddy’s by deciding not to make it with new audiences in mind. In other words, they ultimately decided to just please the fans.

It was a clear applause-bait line at a convention filled to the brim with, yes, fans. But that doesn’t mean the movie is hard to follow. It starts from scratch,
mimicking the premise of the first game: A guy named Mike (Josh Hutcherson) is hired as overnight security guard for an abandoned Chuck E. Cheese-style arcade
restaurant, and encounters some animatronics with strange and eerie origins. There’s no comics-style backstory that demands pre-movie study.
</item 5>

<item 6>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
It is unclear if Bond or Peters somehow knew the patent officer's name ahead of time, but the patent was awarded on Feb. 10, 1891, by a "white-faced and visibly
shaken patent officer," said the magazine.

The boards were then mass-produced by the Kennard Novelty Company, which was sold to Parker Brothers in 1967.

Today, the Ouija board is produced by Hasbro, which markets the product as a way to communicate with the "spirit world." Fox News Digital reached out to Hasbro
for comment but did not hear back by publication time.

"Enter the world of the mysterious and mystifying with the Ouija board! You've got questions and the spirit world has answers — and the uncanny Ouija board is
your way to get them," said the Hasbro website.

HALLOWEEN HORROR MOVIE HOMES AND THE STORIES BEHIND THEM: WOULD YOU DARE TO VISIT?
</item 6>

<item 7>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
—AG

Crimes of the Future

Director: David Cronenberg

Cast: Viggo Mortensen, Léa Seydoux, Kristen Stewart

Where to watch: Hulu

Microplastics: They’re everywhere!

They’re in our lungs, our blood, our food and drinking water; even the air we breathe. What the fuck is it doing to our bodies? We don’t really know, but David
Cronenberg’s 2022 body horror drama sure has an idea of what it might mean for our children. Crimes of the Future imagines a world where humans have lost the
ability to feel pain. In addition to that, several people have developed a disturbing disorder which causes their bodies to spontaneously spawn new organs.

This new reality has spawned a trend: Live surgery, wherein performance artists plagued with this condition tear into their own bodies in an effort to shape
meaning out of this strange new biological fact.
</item 7>

<item 8>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Saloum follows three extremely cool mercenaries whose post-mission flight home gets interrupted. The trio find themselves in a mysterious village where
something is off, and the tension slowly ramps up into a chaotic finale.

The trio of lead actors are absolutely magnetic — Yann Gael (1899), Roger Sallah, and the late Mentor Ba bring the trio of loyal friends who also happen to be
extremely deadly professionals fully to life. And with fantastic costume design, a stirring score, and compelling images from award-winning music video director
Jean Luc Herbulot, Saloum is 84 minutes of genre-bending excellence.

Saloum first premiered at the 2021 Toronto International Film Festival, and the movie went on to win awards at Fantastic Fest and the Vancouver International
Film Festival. And yet, way too few people have seen it. This is your chance to correct the record and help make Saloum the cult classic it deserves to be. —PV

Oct.
</item 8>

<item 9>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Ouija boards and other attempts to converse with the dead are spiritually dangerous practices that should not be viewed as innocent fun, an exorcist priest told
Fox News Digital.

"We too often forget that there is much more to this world than meets the eye," Fr. Dan Reehil told Fox News Digital. "Angels, demons, spirits and souls do
exist and they can have an impact on our life."

Rehill is a priest of the Diocese of Nashville. In 2018, he received exorcism training at Ateneo Pontificio Regina Apostolorum in Rome, and was installed as the
exorcist of the Diocese of Nashville that same year.

DO ANGELS EXIST? OVER HALF OF AMERICANS SAY YES, STUDY FINDS: ‘COMFORT AND REASSURANCE’

An exorcist, said Reehil, "is a priest chosen and installed by a bishop to exercise the office of deliverance ministry.
</item 9>

<item 10>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
—PV

Possession

Director: Andrzej Żuławski

Cast: Isabelle Adjani, Sam Neill, Heinz Bennent

Where to watch: Shudder, AMC Plus, Metrograph

Outside of the most ardent of cinephile circles, Andrzej Żuławski isn’t a name that inspires enthusiastic recognition in the United States. Known for his
transgressive brand of arthouse cinema, Żuławski’s career was stymied by Communist authorities in his homeland of Poland, with many of his early films being
either heavily censored, banned, or, in one instance, nearly destroyed upon release. It also doesn’t help that the few films of his that have been released in
the States have since gone out of print — though that appears to be changing soon.
</item 10>

<item 11>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
If you love the Wolfenstein games or Call of Duty’s Zombies mode, or B-movies with A-movie production, this one is for you. —PV

Oct. 25: Curve

Where to watch: YouTube

Tim Egan’s 2016 horror short inspires the same visceral physical response as watching an episode of Squid Game. A young woman wakes to discover her twisted body
perched precariously on the slope of a strange cliff overlooking a bottomless pit. Her hands caked with blood, the woman attempts to inch herself away from the
pit, each desperate motion teetering on the cusp of survival and oblivion. Will she be able to escape where so many others have failed?

Curve works as a horror short because it leaves so much to the imagination. We don’t know who this woman is, how she ended up in this situation, or what the
purpose of this place even is.
</item 11>

<item 12>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
The story of The Exorcist III’s production is a tangled mess of false starts, studio interference, and thwarted artistic ambitions. Though it was originally
conceived with Friedkin in mind to return as director, he eventually left the project due to creative differences with Blatty. John Carpenter was at one time
tapped to direct, before he too stepped aside to allow Blatty himself to take the reins. Morgan Creek Productions, which financed the film, demanded Blatty
reshoot the film’s final act, which originally ended without an exorcism. Even given these complications, The Exorcist III remains a fascinating and terrifying
film in its own right, with a hodgepodge of fascinating creative choices and literary dialogue that makes the film feel like a sister piece to Blatty’s The
Ninth Configuration. It may not have been the Exorcist sequel that audiences at the time wanted, but it’s still a damn fine picture. —TE
</item 12>

<item 13>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
2016’s Silence is in conversation with, if not a synthesis of, the ideas explored in The Last Temptation of Christ and Kundun; all three are searching,
anti-commercial religious films Scorsese struggled for years to get made.

In all Scorsese’s late-period films (along with the passel of rock documentaries he’s made during this era, including his two on Bob Dylan and one on George
Harrison), Scorsese is consciously returning to certain pet subjects and periods in his work — not to repeat himself, but to revise and add greater perspective.
There’s a sense that he’s trying to adjust his positions with the clear eye of an older person who has seen more of the world, dropped his pretensions, and lost
his capacity for bullshit. His later films return to his old themes and obsessions, but in the process, they’ve become more contemplative.

New tricks

This era has included some radical departures for Scorsese as well.
</item 13>

<item 14>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 14>

<item 15>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The film follows a family (Jonathan Groff, Ben Aldridge, and Kristen Cui) who, after traveling to a secluded cabin in rural Pennsylvania for a vacation trip,
find themselves menaced by a group of four heavily armed intruders who refuse to let them leave. The family is presented with a warning and an ultimatum: Every
single person on the planet is about to die, and the only way to prevent this catastrophe is for one of them to choose to sacrifice themselves for the sake of
humanity. As the family struggles to escape from their captors, the undeniable weight of their situation begins to set in. Could their kidnappers be telling the
truth? And if so, would any of them be willing to submit to the unthinkable cruelty of their fate?

Knock at the Cabin is a film that challenges its audience to look inward for the answer to these questions, all the while witnessing its story unfold.
</item 15>

<item 16>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
It is also one of the best. A pair of siblings awake in the middle of the night to find their home transformed into an inescapable nightmare of yawning
hallways, dimly lit corridors, and looming walls devoid of any windows or doors. As they search aimlessly for safety and familiarity in this otherworldly
situation, the children find that they are not alone in the house, haunted by an unknowable entity that seems to feed on their fear, as it twists their lives
into ever more frightening shapes. Or maybe not! The film’s narrative is notoriously sparse and open to interpretation, but the effect is nonetheless one of the
most unsettling scenarios seen this year. —TE

29. Are You There God? It’s Me, Margaret

Director: Kelly Fremon Craig

Cast: Abby Ryder Fortson, Rachel McAdams, Benny Safdie

Where to watch: Starz, or for digital rental/purchase

Judy Blume’s coming-of-age novel is one of the most challenged in the country, because of its direct discussion of puberty.
</item 16>

<item 17>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
It’s grimly funny and full of shocks. And it’s a smarter, more insinuating take on the growing eat-the-rich subgenre. —TR

23. Dream Scenario

Director: Kristoffer Borgli

Cast: Nicolas Cage, Julianne Nicholson, Michael Cera

Where to watch: Theaters

There is nothing special about Paul Matthews (Nicolas Cage). He’s a frumpy college professor in a small, cold town. He has a wife and daughter and students that
take his biology class because it’s required. And he has started to appear in the dreams of everyone in the world. Writer-director Kristoffer Borgli’s black
comedy about viral fame gives audiences plenty to ponder, with sudden turns both hilarious and deeply uncomfortable. All of it is held together thanks to a
tremendous performance from Cage, in his best role since 2021’s stunner Pig. In Cage’s hands, Paul Matthews’ plight, while farcical, stays grounded in humanity,
and all the petty, cringeworthy foibles that come with it.
</item 17>

<item 18>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Guardians of the Galaxy and Suicide Squad director James Gunn and producer Peter Safran are taking the reins of the newly branded DC Studios, and they’re
bringing a long-term plan to DC with them. The new projects on the DC docket are meant to reboot or reshape DC’s best-known heroes, while reaching into some
deeper corners of the DC canon for more obscure characters. And it’s wrapping up the DCEU era, replacing it with just “the DCU,” a mainline continuity that will
exist alongside other DC film and TV universes. Here’s everything DC is currently planning to put in theaters and on TV screens, in 2023 and well into the
future.

[Ed. note: This story only covers Warner Bros.’ DC projects and doesn’t include The CW’s Arrowverse, which is effectively ending in 2023.]

2023

Aquaman and The Lost Kingdom: Dec.
</item 18>

<item 19>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
This will be the first appearance of WildStorm canon in live-action film.

Supergirl: Woman of Tomorrow

Just as Superman: Legacy is meant to present a new view of Superman for the DCU, Woman of Tomorrow is being billed as “a science fiction adventure” that
“presents a Supergirl viewers are not used to seeing.” The movie will be based on Tom King’s celebrated Supergirl comics, and will presumably not touch on
anything from the six-year run of Supergirl on The CW starring ​​Melissa Benoist.

Swamp Thing

The recent appearance of Man-Thing in Marvel’s black-and-white special Werewolf by Night suggested there can be space for mainstream superhero comics’
occasional forays into EC Comics-style “weird horror” territory. But it’ll be a while before we get to see what that looks like on the DC side.
</item 19>

<item 20>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
—TE

Us

Director: Jordan Peele

Cast: Lupita Nyong’o, Winston Duke, Elisabeth Moss

Where to watch: Netflix

Jordan Peele’s already a horror master just three movies into his career, but Us probably still doesn’t have the reputation it deserves. His 2019 psychological
slasher had the unfortunate fate of following up the cultural phenomenon of Get Out, so it had a hard time breaking through, in the way that sophomore projects
often do. But taken on its own terms, Us is a fantastic little horror movie with tons of atmosphere and an underground society’s worth of great scares.

The movie follows the Wilson family, whose vacation is interrupted by the arrival of a group of doppelgängers who match up with each member of the family
perfectly. The clones, it turns out, are called Tethered, and where they come from is very complicated.
</item 20>

<item 21>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
But before any kind of explanation of the Tethered, what we see is a parade of violent attacks, home invasions, and some very tense encounters between Lupita
Nyong’o and herself.

Us may not be Peele’s best movie, but it is a fascinating mix of slasher thrills and world- building, supported by a fantastic cast all operating at their A
games. While the entire cast is great, Elizabeth Moss is a particular standout for her extremely brief but extraordinarily loathsome role as one of the family’s
friends. Her performance gives this movie so much of its weird off-kilter vibe, and leads to some of its most unstintingly and gleefully over-the-top violence.
Alongside the terrifying tone, Peele manages to build an entire second world underneath our own, and will give you a very unhealthy fear of what you’re really
seeing when you look in the mirror. —AG
</item 21>

<item 22>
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
</item 22>

<item 23>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Howard Shore’s growling, guttural score is engrossing, while the leading trio of performances by Mortensen, Seydoux, and Stewart are a virtual match made in
heaven in bringing to life this speculative slice of post-human hell on Earth. In short: It’s a great film and highly recommended, but whatever you do, don’t
see it on a full stomach. Trust me. —Toussaint Egan

Cure

Director: Kiyoshi Kurosawa

Cast: Kōji Yakusho, Tsuyoshi Ujiki, Anna Nakagawa

Where to watch: Criterion Channel

Kiyoshi Kurosawa’s 1997 horror masterpiece Cure follows Kenichi Takabe (Kōji Yakusho), a Japanese detective frustrated by an inexplicable rash of seemingly
unconnected murders that nevertheless all appear to be connected, despite none of the perpetrators having known each other or having any recollection as to what
possessed them to do it.
</item 23>

<item 24>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
When a tech whiz (Allison Williams) has to take responsibility for her dead sister’s kid, she distances herself by building a robot to handle parenting for her.
It goes badly. Scripted by Akela Cooper with the same shamelessly messy, giddy verve she brought to Malignant, M3GAN is a good time for knowledgable horror
fans, packed with referential humor, but still channeling some real anxiety about the place computers have in our lives and how far that’ll eventually go. —TR

33. When Evil Lurks

Director: Demián Rugna

Cast: Ezequiel Rodríguez, Demián Salomón, Luis Ziembrowski

Where to watch: Shudder, AMC Plus, or for digital rental/purchase

Demián Rugna’s gory possession movie isn’t just the usual barrage of religious imagery and religious anxiety: It’s much more concerned with bigger, sadder
thoughts on the ways our institutions keep failing us, and the ways we fail each other and ourselves.
</item 24>

<item 25>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
But he makes great use of expressive close-ups (often of himself) and shallow focus, with a few creepy It Follows-like shots of blurry figures approaching from
the distance, and a terrifically claustrophobic scene inside an MRI machine. Dalton’s college story, meanwhile, occasionally borders on campus-prank zaniness:
It includes what can only be described as a puke ghost, and there’s one amusing use of the horror movie cliche about the haunted little kid who makes terrifying
drawings of the ghouls only he can see. (Naturally, that kid grows up to become a star pupil in an insufferable freshman art class.)
</item 25>

<item 26>
Every movie and show coming to Netflix in November (Polygon, 2023-11-01T12:00:00+00:00)
Locked In (Netflix Film)

From Netflix: A kindly nurse tries to unlock the secrets of a coma patient’s injuries — and discovers the bitter rivalry, infidelity, betrayal and murder behind
them.

Mysteries of the Faith (Netflix Documentary)

From Netflix: Mysteries of the Faith is a sweeping docuseries exploring the secrets of Christianity’s most legendary artifacts. From the Veil of the Veronica to
the Holy Nails, these cherished objects have mystified and inspired millions for centuries, but only a few have seen them up close and personal. Until now.

Nuovo Olimpo (Netflix Film)

From Netflix: In 1970s Rome, a casual encounter between Enea and Pietro at a movie theater turns into an unforgettable romance — until destiny pulls them apart.

Till Murder Do Us Part: Soering vs. Haysom (Netflix Documentary)

From Netflix: Did Jens Soering murder his girlfriend’s parents in 1985 — or was she the killer? This docuseries digs into questions that still swirl around the
case.
</item 26>

<item 27>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
I vividly remember telling friends how exciting and debauched the movie was, and their response surprised me: “Clearly you haven’t seen Possessor.”

That night, I rectified this, and dear readers: They were right. As disturbing and mystifying as I found the world of Infinity Pool, Possessor was all that and
more. And I haven’t been able to get it out of my brain since. Which is… fitting, considering the movie.

Andrea Riseborough (Mandy, To Leslie) plays an elite corporate assassin who is able to inhabit other people’s bodies, getting closer to her victims by posing as
people already in their lives. It’s a haunting premise, and one Possessor takes full advantage of, both in the moments of action and in the assassin’s
contemplation about what her identity truly even is.

Possessor is an unforgettable entry into the psychological horror canon, and it brings a little sci-fi into your Halloween celebrations. Don’t miss it. —PV

Oct.
</item 27>

<item 28>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
You’re here for gory violence, and boy, is there a lot of it. The director has bragged that the team used 2.5 tons of fake blood while filming the movie, and it
certainly shows. It’s one of the goriest movies I’ve ever seen, and that gore is augmented by terrific sound design, which builds the monster up into something
well beyond the realm of humankind by making its movements sound metallic. It’s a machine designed for killing, and Project Wolf Hunting is a movie designed for
a bloody good time. —PV

Oct. 17: Kuroneko

Where to watch: Criterion Channel, Max

Like his 1964 film Onibaba (which we featured in our 2021 Halloween countdown), Kaneto Shindo’s 1968 supernatural horror film is a cerebral, gorgeous, and eerie
drama set amid the tumultuous Sengoku period of Japanese history.
</item 28>

<item 29>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
But director and co-writer Matt Reeves found an effective take on the Dark Knight that resonated with audiences and landed solidly at the box office, and DC
immediately greenlit a sequel, again with Robert Pattinson as the Caped Crusader. No plot details are clear yet, though Pattinson and Reeves have been
blue-skying about a lot of things they’d like to do: The Court of Owls storyline, maybe? Mr. Freeze? Calendar Man, for god’s sake?

Undated

The Penguin

HBO Max’s TV spinoff of Matt Reeves’ The Batman is meant to bridge the gap between that movie and Reeves’ sequel, as Penguin (Colin Farrell) solidifies power in
the Gotham underworld immediately after the death of Carmine Falcone (John Turturro) in the movie.
</item 29>

<item 30>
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
</item 30>

<item 31>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
He is dared to spend the night in a haunted house with a hopping vampire — a dare he accepts, because he is “Bold” Cheung, after all. What follows is a Looney
Tunes-style slapstick action horror movie with legitimate scares (the vampire makeup is terrific: gray with a gross texture, like a wet papier-mâché mask),
dazzling rhythmic martial arts choreography, and perfectly placed dashes of comedy (there’s even an extended Duck Soup homage).

Sammo is truly one of the greatest directors to ever do it, but he doesn’t get the proper credit globally because of the genres (and nation) he’s primarily
worked in. The jaw-dropping choreography and onslaught of funny bits are outstanding, but it’s his skill with the camera that has always separated Sammo from
his counterparts.

Bringing it back to his old friend Yuen Biao for a second — Biao co-stars as the silent vampire, and does a terrific job selling the undead creature’s fight
sequences with stiff limbs and startling hops.
</item 31>

<item 32>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
(Thomas has plenty of closely held secrets of his own.) And Evans’ commitment to violent mayhem gives this one some memorable moments that are likely to haunt
you later, in the dark. —Tasha Robinson

Oct. 6: Dracula 2000

Where to watch: Max

With the scars of nu-metal having healed and Olivia Rodrigo’s Paramore-infused pop tracks having gone full “vampire,” now is the time to give Gerard Butler’s
half-bare-chest take on Dracula the respect it’s due.

Maybe the most Dimension Films movie to ever bear the Dimension Films studio logo (close second: The Faculty), Dracula 2000 finds a group of thieves — including
of-the-moment faces like Omar Epps, Jennifer Esposito, and Shane West! — transporting a stolen silver coffin from London to New Orleans. They think there’s
treasure inside. Are they idiots? Absolutely. And when they find Dracula instead of gold doubloons or whatever, they unleash hell.
</item 32>

<item 33>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Lanterns

The 2011 live-action Green Lantern movie (starring Ryan Reynolds as original Green Lantern Hal Jordan) was such a legendary flop it scuttled DC’s plans at the
time for a new interconnected superhero universe, and Reynolds keeps finding new ways to publicly mock the film, especially in his Deadpool movies. This
intergalactic-cop TV series will attempt to revive Hal Jordan for the screen, teaming him up with later Green Lantern John Stewart to “uncover a dark mystery.”

Paradise Lost

This series is set in Wonder Woman’s home island of Themyscira, and DC’s press release says it “focuses on the genesis and political intrigue of an island of
all women.” Sounds a bit like The Lord of the Rings: The Rings of Power, in terms of turning a familiar fantasy story into a political origin story. It’s
unclear as of yet whether Wonder Woman herself will have a role in the story, and whether the series will connect with Patty Jenkins’ Wonder Woman movies.
</item 33>

<item 34>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Happy Friday, Polygon readers! Each week, we round up the most notable releases to streaming and video rental, highlighting the biggest and best new movies for
you to watch at home.

This week’s biggest debut is Spider-Man: Across the Spider-Verse, which is now streaming on Netflix. That’s not all, as Insidious: The Red Door — the fifth
installment in the Insidious horror franchise — also arrives on the platform this week alongside Jawan, one of the biggest Indian action movies of the year.
There’s plenty more exciting releases this week too, with A Haunting in Venice now streaming on Hulu, the Italian superhero movie Freaks vs. the Reich on Prime
Video, plus the premiere of The Kill Room and Outlaw Johnny Black from director-star Michael Jai White on VOD.

Here’s everything new to watch this weekend!
</item 34>

<item 35>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Dead Boy Detectives

In spite of a series of cancellations and shake-ups at Max, Neil Gaiman confirmed in January 2023 that the streamer’s Sandman comics spinoff Dead Boy Detectives
was actively in production. But that February, the news broke that Max had sold the series to Netflix, because it doesn’t fit with James Gunn’s plans for Warner
Bros. DC content. The series is based on a pair of ghost boys, Charles Rowland and Edwin Paine, who were introduced in Sandman’s Season of Mists storyline and
later got their own 2001 comics miniseries. They also turned up in season 3 of Max’s Doom Patrol series.
</item 35>

<item 36>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
This incredibly dark and squirmy movie is much quieter and more internal than Evil Dead Rise, but it sure puts the screws to the audience, especially as it
builds to an unforgettable, horrifying climax. —TR

Oct. 20: Silent Hill

Where to watch: Peacock

The mid-2000s were a no man’s land for horror movies. By 2006, we were four years out from the blockbuster prestige of Gore Verbinski’s The Ring and the
J-horror import boom that followed it in America, and only just beginning to transition into the Saw-dominated years of “realistic” horror. More importantly, we
were still almost a decade away from the arthouse horror boom that would kick off closer to 2014 with films like It Follows. This was exactly the environment
Silent Hill was released into, and it deserved so much better.

The movie follows Rose, whose daughter, Sharon, is plagued with awful episodes of sleepwalking and nightmares about the mysterious abandoned town of Silent
Hill.
</item 36>

<item 37>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
In the movie, a group of people from different walks of life — students, disillusioned activists, service workers, punks — gather in Texas with a plan: Blow up
an oil pipeline and finally enact some real change. And the movie absolutely rules.

The movie takes the best parts of the heist thriller genre (a likable crew who each brings their own specialized skills, a worthy cause, a focus on the process,
a tense finale) and discards the rest (notably, there is no major police/investigator B-plot). It’s a perfect marriage of the genre and the movie’s radical
politics, without sacrificing either. Pipeline is also just an impeccably crafted movie, with strong location work that makes the most of America’s vast
landscapes, hinting at past beauty ruined by industrialization. And it’s all supported by great performances from emerging stars, especially Forrest Goodluck
(The Revenant), who excels as a quiet, awkward, self-taught explosives expert.
</item 37>

<item 38>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
And Thirst, his most overt foray into horror, may also be his steamiest movie (a high bar, considering the excellent The Handmaiden).

Frequent Park collaborator Song Kang-ho stars as a Catholic priest who volunteers for a medical experiment. The experiment instead turns him into a vampire,
giving him a lust for blood… and also for the wife of an old friend.

In many ways, this movie is in close relationship to his two most recent releases — The Handmaiden and Decision to Leave. It pairs the eroticism of the former
with the charged relationship dynamic of the latter, to gripping effect. With Park’s typical attention to detail and eye for arresting images (as well as his
wicked sense of humor), Thirst is an unconventional and sexy Halloween watch. —PV

Oct.
</item 38>

<item 39>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
—PR

13. Godzilla Minus One

Director: Takashi Yamazaki

Cast: Ryunosuke Kamiki, Minami Hamabe, Yuki Yamada

Where to watch: Theaters

Godzilla fans aren’t wanting for new media, including the recent Apple TV series Monarch. These recent releases, while enjoyable, have taken a distinctly
Hollywood approach, building out a mythology in the style of the MCU. Godzilla Minus One is the first Japanese live-action Godzilla film from Toho since the
brilliant, post-Fukushima Shin Godzilla. And it returns to the original recipe.

Minus One is a throwback: to the post-WWII Tokyo setting, to 1950s human melodrama, and to a kaiju singularly focused on the obliteration of large, human-made
structures.
</item 39>

<item 40>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Beleaguered movie theaters got a boost this year from film fans who made an event out of seeing two radically different movies back-to-back: a slyly satirical
movie about a living fashion toy, and a heavy, grim historical drama about the father of the atomic bomb. While Barbie and Oppenheimer do have a clear theme in
common, they’re still radically different movies. But the way they collectively dominated the 2023 box office and the cultural discussion is a strong reminder
that regardless of tone or topic, a great story, told passionately, stands out. Cinephiles can be drawn to just about any movie in any genre, if it’s well
crafted and engaging, no matter what kind of fruit it is.

Here at Polygon, we have pretty eclectic collective tastes: Some of us are hungriest for action, horror, epic fantasy, or challenging science fiction, while
some of us prefer complicated drama or dark neo-noir, and others are drawn to musicals, comedy, animated adventures, and other lighter fare.

Our best-of-the-year list reflects that range.
</item 40>

<item 41>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
The possessed-animatronics horror video game Five Nights at Freddy’s is less than a decade old, but a movie version has been in the works almost since the game
launched, which seems especially protracted for a development process. Warner Bros. bought the movie rights in 2015, and the project moved over to Blumhouse a
couple of years later. Game creator Scott Cawthon wrote and rewrote the script, while kid-horror filmmakers like Gil Kenan (Monster House) and Chris Columbus
(Gremlins, the first Harry Potter and Percy Jackson movies) signed on and jumped off the project.

Finally, under director Emma Tammi, the film is hitting theaters simultaneously with a Peacock streaming debut. The franchise’s most hardcore fans probably
consider themselves beyond ready to watch the Freddy’s film. But what about everyone else? If you’re not sure, have a look at this handy (and extremely
spoiler-light) Q&A.
</item 41>

<item 42>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
“People are paid shit now so there’s no middle class any more so they desperately need these Black Friday sales in order to get all the Christmas gifts for
their kids, otherwise they can’t afford them. So then you have the very few at the top sitting in their mansions watching all the rats fighting over these
crumbs, and there’s something really sick about that, that everyone’s been reduced to fighting for televisions and electronics because the only way they can
afford them is on this one sale day, while the few at the top get richer and richer.” Horror, the genre – even among films built on flimsier precepts than
Thanksgiving – has a long history of reflecting the tumult and anxieties of the wider culture in which they were created.
</item 42>

<item 43>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
It’s got a perfect premise (possession as a party drug), a brilliant turn you saw coming from the start but that hits even better than you expected, and it ends
before it wears out its welcome. It helps that it’s also one of the most stylish and shocking horror movies of the year.

Between its abrupt bursts of violence, possession-party montages, and creeping family tension, by the time Talk to Me’s brisk (just under 90 minutes before the
credits roll) run time is up, it feels like you were one of the lucky kids who let go of the demon hand at exactly the right moment for the maximum high. —AG

30. Skinamarink

Director: Kyle Edward Ball

Cast: Lucas Paul, Ross Paul, Dali Rose Tetreault

Where to watch: Hulu, AMC Plus, Shudder, or for digital rental/purchase

Skinamarink is hands down the most peculiar and divisive horror film to come out in 2023. It is also one of the best.
</item 43>

<item 44>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—PV

Oct. 11: Heck

Where to watch: YouTube

Skinamarink has proven to be one of the most polarizing horror releases of 2023. Kyle Edward Ball’s feature debut about two children trapped alone inside their
home by a malevolent entity eschews the formal conventions of traditional cinematography and plot, consisting instead of a series of canted-angle shots of dark
hallways and yawning darkness that forces the audience to ruminate on the horrors that lay therein. Personally, I vibed with it heavily, and so it should come
as no surprise that I quite enjoyed Ball’s 2020 short film Heck as well.

Conceived as a “proof of concept” for Skinamarink, the short is told from the perspective of a young child who wakes in the dead of night to the blaring sound
of their mother’s television set. With their mother seemingly nowhere to be found, the child is left to their own devices, with no means of either leaving the
house or calling for help.
</item 44>

<item 45>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
But an effective creepy-kid movie requires a spectacular creepy kid performer. James Quinn Markey fully delivers in The Hole in the Ground, the debut feature of
Evil Dead Rise director Lee Cronin. But the movie isn’t just about a scary child — it’s about all the psychological baggage involved in dealing with one.

Seána Kerslake stars as Sarah, a woman recently moved to the Irish countryside with her young son, Chris (Markey). After an unnerving incident, she starts to
believe Chris has been replaced by an inhuman doppelgänger. There’s plenty of evidence that it’s true, at least for the audience. But an erratic, violent local
woman who also believes her son was replaced serves as a warning for Sarah, both about how she can expect the community to dismiss her anxieties, and more
potently, as a dark mirror of her fears, a suggestion that she might just be losing her mind.
</item 45>

<item 46>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Every person reads like a threat, and every new competitor or friend seems to be looking for a new way to drain the life out of the people around them — until
they finally actually do it. But, like all Refn projects, what really sets The Neon Demon apart is how it looks. The griminess of the movie’s world turns
brightly lit photo shoots into shadow-filled nightmares, with people who stalk the sets like jungle predators.

Though The Neon Demon didn’t get the same acclaim as other so-called elevated horror movies from the time, looking back, it fits perfectly among the ranks of
The Witch, It Follows, and Under the Skin. Refn’s nightmarish modeling movie is dripping with cynicism, cruelty, and a creeping atmosphere, with more meanness
than almost any other movie from the era could muster. But it’s all in the pursuit of beauty, of course. —AG

Oct. 16: Project Wolf Hunting

Where to watch: Hi-Yah!
</item 46>

<item 47>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
It’s an idea that dates as far back as the spiritualism movement of the late 19th century, and one that takes on a frightening and fascinating dimension in
Kiyoshi Kurosawa’s post-Y2K horror-thriller Pulse.

Alternating between two storylines, Kurosawa’s film follows a group of young adults and university students as a rash of inexplicable disappearances and
suicides occurs around Tokyo. As the protagonists investigate further, they slowly uncover a shocking revelation: The souls of the dead are spilling over into
the mortal world and ensnaring their unsuspecting prey through the very infrastructure of the internet. By the time they realize this, however, it’s too late;
the unearthly contagion has taken on a life of its own, and the only way to survive is cling to what few connections they have left.
</item 47>

<item 48>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
New tricks

This era has included some radical departures for Scorsese as well. 2004’s The Aviator is his most conventional movie to date, the most traditional,
Oscar-baity, Old Hollywood biography he’s made. It’s best understood as a director-for-hire palate-cleanser after Scorsese completed the odyssey of making the
perpetually troubled Gangs of New York. 2010’s Shutter Island is horror and suspense, an expert exercise in pure genre, part Hammer Films and part Alfred
Hitchcock. It also contains some of the most inventive, moving, and painterly visuals he’s ever committed to film.

And 2011’s Hugo is perhaps the hardest Scorsese film to imagine a younger Scorsese making. It’s a 3D Robert Zemeckis-style family film that’s also about the end
of life and about immortality in art.
</item 48>

<item 49>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
When Takabe’s investigation leads him to a suspect, a student of psychology and mesmerism known as Mamiya (Masato Hagiwara), he finds himself plunged into a
conspiracy that threatens to engulf anyone who gets too close.

In Cure, violence is less an act of premeditation or passion as it is a virus, coursing its way through the bloodstream of society, corrupting innocent
bystanders not unlike aberrant cancer cells attacking from within without ever understanding why they did so in the first place. How do you confront a horror
like that, much less stop it? The answer is as simple as it is terrifying: You can’t. —TE

Eyes Without a Face

Director: Georges Franju

Cast: Pierre Brasseur, Édith Scob, Alida Valli

Where to watch: Max, The Criterion Channel

Georges Franju’s influential 1960 film is a master class in supernatural fantasy horror.
</item 49>

<item 50>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

If there’s one thing we love here at Polygon, it’s the Halloween season.

We cover horror year-round, whether it’s the best horror movies you can stream at home or the best horror movies on Netflix, and generally, we have our finger
on the undead pulse of the newest and ghastliest releases in horror. We even have a list of the best horror movies of the year (ranked by scariness, of course).

Even still, Halloween is an especially spooky time of year, and it warrants special attention and celebration.
</item 50>

<item 51>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Rather than managing to find his family, all he finds is an abandoned mining town. For most of the movie, the women’s frantic running and hiding from monsters
is paralleled by Christopher wandering around the exact same areas, filled with a dreadful sense that his family is close, but completely unable to see them or
the horrors threatening to kill them. It’s not a subtle metaphor for the differences in the ways that men and women go through the world, but it is an effective
one, and it manages to create a level of crushing existential terror and defeat that few movies ever come close to. —AG

Oct. 21: Suspiria (2018)

Where to watch: Prime Video, Freevee

Dario Argento’s 1977 Suspiria is a horror masterpiece, the sort of film even the best directors would face insurmountable odds of matching with a remake.
</item 51>

<item 52>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

Making a collaborative list of the year’s best movies usually feels like trying to form a committee to definitively rank apples and oranges. How do you account
for personal tastes? For access, when a given movie — er, fruit variety — is only available in certain markets at certain times? For the fact that apples and
oranges are just so qualitatively different that they don’t have a lot in common except juiciness and vitamin C content?

Fortunately, 2023 has its own peculiar answer, in the form of the Barbenheimer phenomenon.
</item 52>

<item 53>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
2024

Joker: Folie à Deux: Oct. 4

Todd Phillips’ acerbic 2019 drama Joker — effectively a DC-themed riff on Martin Scorsese’s King of Comedy — didn’t necessarily call for a sequel. It ends in a
wide-open place that invites viewers to write their own next chapter. But nothing breeds sequels like success, and the first Joker was a billion-dollar hit for
DC during a period where it was struggling to find that kind of payday from any of its properties. It feels like DC may have handed Phillips a blank check and a
free rein — at least, that seems like the best way to explain why the Joker sequel is reportedly a musical thriller with ​​Joaquin Phoenix reprising his role as
Arthur Fleck/the Joker, and Lady Gaga taking on the role of Harley Quinn. Zazie Beetz will be back as Arthur’s neighbor and entirely unwitting love interest,
Sophie.
</item 53>

<item 54>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Don’t miss it. —PV

Oct. 28: Opera

Where to watch: Shudder, Tubi, Vudu

You can’t get more than five minutes into a conversation about Italian horror without mentioning Dario Argento, the giallo master.

Opera represents the last hurrah of Argento’s hot streak throughout the ’70s and ’80s. It’s an extravagant horror-thriller that combines high-minded aesthetics
with the viscerality of slasher cinema. The film follows Betty, the understudy to a famous opera singer, who is selected to play the role of Lady Macbeth after
the star suffers a terrible accident. While preparing for her first big performance, Betty is subjected to a terrifying ordeal when she is attacked by a
mysterious unseen assailant who tapes needles under her eyes and forces her to watch as her boyfriend is mutilated. Barely escaping with her life, Betty seeks
the aid of Marco, the play’s director, in apprehending the culprit before they can claim another victim.
</item 54>

<item 55>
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
</item 55>

<item 56>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Rudolf is careful to never speak about his job while at home.

This may sound like it sidelines the tragedy and horror of the Holocaust, centering the story on the culprits rather than the victims, but Glazer’s carefully
measured detachment lets the situation speak for itself, as the quiet part gets louder and more horrific throughout the film. This creates a completely
different kind of Holocaust film from almost any we’ve ever seen, and one that is essential in understanding the scale and depth of its evils. —AG

21. Priscilla

Director: Sofia Coppola

Cast: Cailee Spaeny, Jacob Elordi, Dagmara Domińczyk

Where to watch: Theaters

I won’t spoil it, but perhaps the best needle drop of the year arrives at the end of this Priscilla Presley biopic: a stone-cold tear-jerker so apt it takes
your breath away, and a song with a complex history that adds multiple layers of delicious dramatic irony to the scene. Nobody ever accused Sofia Coppola of
lacking taste.
</item 56>

<item 57>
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
</item 57>

<item 58>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
In 2021, Quentin Tarantino defended his intention to make “just” 10 movies and retire, saying, “I know film history, and from here on in, directors do not get
better.” That view of both artistry and film is squarely at odds with Martin Scorsese’s historic body of work. Scorsese had already made his 10th feature-length
narrative film by 1986. He is now 80 years old, and his 27th, Killers of the Flower Moon, is a strong argument that directors are still capable of
groundbreaking greatness late in life — and in Scorsese’s case, continued exhilarating experimentation and discovery.

Since the year 2000, Scorsese has curated a 23-year career within a career, and the quality and variety of his films have come not in spite of his age and
experience, but because of it. His movies have never been more relevant than they became during the past two decades.
</item 58>

<item 59>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Unlike A Nightmare on Elm Street or Friday the 13th, however, Freddy’s is rated PG-13, rather than R.

So is it really as kid-friendly as other PG-13 IP movies, like Aquaman or Captain Marvel? That will depend a lot on the kid in question, of course, but the
movie is far from an unrelenting thrill ride. It isn’t as intense as fellow PG-13 horror movies The Ring or Drag Me to Hell. The most ghoulish aspects of the
Freddy’s backstory are kept off screen or entirely unmentioned, and none of its set-pieces seem like pure nightmare fuel. Several of the titular five nights
pass without much incident at all.

That said, there are plentiful cheap music-sting jump scares and a few gruesome bits of junior-level gore. Violence-wise, this is a harder PG-13 than your
average superhero movie, which will probably only entice its younger YouTube-versed fans even more.
</item 59>

<item 60>
Watch great noir this Noirvember (Polygon, 2023-11-15T16:00:00+00:00)
in almost every scene. —TR

More in this category: Bound, Fargo, Lost Highway, U-Turn, Body Heat, The Drowning Pool, Memento, Shutter Island, Blade Runner, Nightmare Alley (2021)
</item 60>

<item 61>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
There’s nothing wrong with that. —Oli Welsh

47. Fist of the Condor

Director: Ernesto Díaz Espinoza

Cast: Marko Zaror, Eyal Meyer, Gina Aguad

Where to watch: Hi-Yah!, free with a library card on Hoopla, free on Tubi and Plex

Fist of the Condor is a martial arts throwback where Marko Zaror (John Wick: Chapter Four) plays twin brothers at odds with each other over an ancient text.
Zaror, who also choreographed the movie’s fight scenes, excels. There are high-flying kicks, rapid displays of martial arts forms, and the drama inherent to
great cinematic fights.

The movie is at its best when leaning into the action, but that’s not all it has to offer. Director Ernesto Díaz Espinoza shoots the landscape of Chile in a way
that builds the drama of the fights and adds an element of tranquility to the chaos.
</item 61>

<item 62>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Maybe Hollywood as a whole took away the wrong lesson (we’ve seen so many multiverse movies), but Into the Spider-Verse redefined genre staples.

The sequel continues to raise the bar. It’s a little busier than the first, pulling in more characters, more frantic visuals, more emotional throughlines, but
it’s still bold, daring, and unlike anything else in the superhero movie sphere.

As the characters bounce across the multiverse, the animation style shifts, with each character rooted in a different style. Spider-Gwen’s world is rendered
with watercolors, which shift according to the tone of her story. She gets a step up in this movie — a second chance for Gwen Stacy, whose previous iterations
across media have not ended well. Meanwhile, Spider-Punk, the brash counterculture rebel, is made up of collaged bits, and animated against the norm so he
stands out even more. Every frame of the movie is a visual feast, just bursting with lovingly rendered details.
</item 62>

<item 63>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
The Thing follows a group of researchers working at an Antarctic base. Suddenly, a dog from a local Norwegian camp rushes into their base, with Norwegian men
hot on its heels, trying to kill it by any means necessary. However, once the American crew takes the dog in and shelters it, they discover it’s an alien that
can transform into any living creature, mimicking it perfectly — and that makes every one of them a suspect.

It’s one of the great paranoid thriller premises of all time, but it just so happens to also be filled with gross and fantastic alien gore. There’s nothing
quite like The Thing.
</item 63>

<item 64>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Elizabeth comes with an open mind, ready to inhabit Gracie and fully understand her. And yet, across Todd Haynes’ May December, we see how nothing is as simple
as Elizabeth — or the audience — thinks. Gracie is always more than meets the eye: more emotional, more aware, more monstrous. And throughout the movie, Haynes
expertly teases out the two women’s mysteries as they each try to craft an identity around the other.

Haynes’ film certainly has callbacks to other, classic movies about selfhood. But in a way, May December feels most in line with something like The Rehearsal,
which also has a lot on its mind about how blurry the line between real life and performance can be, and particularly how traumatic it is to ask kids to behave
like adults. It’s something Melton’s Joe is tragically caught in the middle of, and something May December always has on its mind, even when it feels like it’s
about other things.
</item 64>

<item 65>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—CP

Oct. 22: Pan’s Labyrinth

Where to watch: Available to purchase on Amazon, Apple, and Vudu

Not just a great horror movie, but one of the Great Movies, Pan’s Labyrinth is among the best examples of a fairy tale for adults. Set during the aftermath of
the Spanish Civil War, Pan’s Labyrinth follows Ofelia (Ivana Baquero) after her pregnant mother takes her to live with her new stepfather, Captain Vidal (Sergi
López) — a fascist Falangista hunting down the republican rebels that are hiding out in the Spanish forest.

In this terrifying time, Ofelia encounters a faun, a mythical creature that claims she is the reincarnated Princess Moanna, daughter of the king of the
underworld. The Faun (Doug Jones) tells her that if she completes three tasks, she can return to the king and queen and live forever as princess of the
underworld.
</item 65>

<item 66>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Alex Hirsch’s paranormal comedy show about 12-year-old twins Dipper and Mabel, who solve supernatural mysteries in their great-uncle’s home in rural Oregon, is
the perfect entry point for young horror-loving audiences. It’s a pastiche of The X-Files, Twin Peaks, and Adventure Time all rolled into one, with the
freewheeling, funloving spirit of a summer vacation. There’s tons of fantastic episodes to choose from, but if you’re looking for an especially spooky one to
get in the Halloween spirit, you can’t go wrong with “Northwest Mansion Mystery.”

A ghost has taken up residence in the mansion estate of the wealthiest family in Gravity Falls on the eve of their annual party, and Dipper has been enlisted to
exorcize it. Upon arriving at the mansion, Dipper and popular girl Pacifica Northwest uncover a dark family secret that’s been buried for generations, one that
threatens to not only tarnish the family’s reputation, but engulf the entire town.
</item 66>

<item 67>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
There’s nothing quite like The Thing. —AG

The Unfriended movies

Director: Levan “Leo” Gabriadze (Unfriended); Stephen Susco (Unfriended: Dark Web)

Cast: Shelley Hennig, Moses Storm, Renee Olstead (Unfriended); Colin Woodell, Rebecca Rittenhouse, Betty Gabriel (Unfriended: Dark Web)

Where to watch: Criterion Channel (Unfriended); Digital rental/purchase (Both movies)

As many people have learned over the past few years, there aren’t that many things scarier than a video call you can’t leave.

A masterfully contained horror movie that makes full use of its (at the time) groundbreaking gimmick, Unfriended is a tense teen horror movie that takes place
entirely on a character’s laptop screen. Definitely watch it on a laptop if you can, and check out the very good sequel Unfriended: Dark Web if you dug this
one.
</item 67>

<item 68>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
The best new TV on Peacock

The Continental: From the World of John Wick

Creators: Greg Coolidge, Kirk Ward, Shawn Simmons

Cast: Colin Woodell, Mishel Prada, Hubert Point-Du Jour

I entered The Continental warily. The world of John Wick didn’t exactly need a prequel series, and it was hard to imagine a television show could come anywhere
close to matching the exhilarating highs of the movies’ action sequences.

But early on, one thing gave me hope: The hiring of action legend Larnell Stovall to lead the show’s fight sequences. And boy, did Stovall and his team deliver:
From the show’s opening heist sequence to the incredible rooftop fight in the third episode, The Continental delivers reliable bangers throughout its
three-episode run. The show smartly avoids becoming too loyal to the movies’ visual style — something the miniseries could never accurately mimic on a more
limited budget.
</item 68>

<item 69>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
The film centers on Arletty, a young woman who journeys to the remote coastal town of Point Dume, California, to track down her missing father, a reclusive
painter who is plagued by disturbing visions of an impending apocalypse. After crossing paths with an eccentric aristocrat and his groupie companions, the group
bears witness to the realization of the painter’s prophecy, as the townspeople are transformed into flesh-eating ghouls and the messiah of evil makes his return
to the mortal realm.

At times convoluted and bizarre, Messiah of Evil is a genuinely entertaining horror thriller filled with memorable scares and chilling set-pieces. From a
cross-eyed albino man gleefully devouring a field mouse whole to a unsuspecting woman watching a Western as the theater around her slowly fills with ravenous
undead zombies, it’s a dreamy and frightening experience that lands somewhere between the ineffable gothic horror of H.P. Lovecraft and the anti-consumerist
allegories of George A. Romero.
</item 69>

<item 70>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
—Pete Volk

Annihilation

Director: Alex Garland

Cast: Natalie Portman, Jennifer Jason Leigh, Gina Rodriguez

Where to watch: Netflix

Annihilation might be the creepiest movie about plants ever made (with all due respect to The Ruins.)

Annihilation follows a group of scientists (played by a phenomenal group of actors) investigating an area struck by a meteor. The area that was hit has slowly
spread and grown into what’s now known as The Shimmer, an area where nature seems to be taking over everything around it, but it’s a different kind of nature;
strange, unnaturally green plants grow over everything, and creatures (animals and humans) slowly merge with the vegetation around them. At the center of all of
this is a lighthouse the group must reach. Annihilation helps realize this strange Earth-but-not incredibly well, with beautiful and haunting production design
and a finale as memorable as any horror movie on this list.
</item 70>

<item 71>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Our latest update added Encounters of the Spooky Kind.

Editor’s pick: Encounters of the Spooky Kind

Director: Sammo Hung

Cast: Sammo Hung, Chung Fat, Dick Wei

Where to watch: Criterion Channel

This Halloween, I had one goal: Finally watch Sammo Hung’s jiangshi (Chinese hopping vampire) martial arts comedy Encounters of the Spooky Kind. It was finally
added to streaming via the Criterion Channel earlier this fall after years of being unavailable digitally. And reader, my priorities were correct, because this
movie is an absolute blast.

Best known for his collaborations with childhood friends Jackie Chan and Yuen Biao, Sammo’s excellence as a director, choreographer, and performer are on full
display in what is frequently a one-man show.

Sammo directed the movie, co-wrote it, choreographed the action, and stars as Bold Cheung, a pedicab driver and skilled martial artist who’s also kind of a
dolt.
</item 71>

<item 72>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
His movies have never been more relevant than they became during the past two decades. With each subsequent release, as his career winds down, critical
appreciation for him grows. Scorsese worship is the one remaining form of gerontocracy America is perfectly content with, and with good reason.

In the 21st century alone, Scorsese has made nine feature-length narrative films: Gangs of New York, The Aviator, The Departed, Shutter Island, Hugo, The Wolf
of Wall Street, Silence, The Irishman, and now, Killers of the Flower Moon. His stretch from 1976’s Taxi Driver through 1990’s Goodfellas is still his peak run,
the films that defined his style and his perspective. But decades from now, the nine features he’s made since 2000 won’t be looked back on as half-baked,
indulgent afterthoughts from a diminished artist who lost his fastball, a fate some great auteurs suffer in old age.
</item 72>

<item 73>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Inspired by Żuławski’s own tumultuous divorce in 1976 and his subsequent struggles with suicidal ideation, Possession blurs the line between the
autobiographical and the phantasmagorical, with hysterical performances by Neill and Adjani that vacillate between disturbing, comical, and disquietingly
sympathetic. An inspiration for everything from Ari Aster’s Midsommar to the 2016 music video for Massive Attack’s “Voodoo in My Blood,” Possession is an
essential watch for any serious horror fan. —TE

[REC]

Directors: Jaume Balaguero, Paco Plaza

Cast: Manuela Velasco, Ferran Terraza, Martha Carbonell

Where to watch: Prime Video

One of the best and most disturbing found-footage movies ever, [REC] follows a TV reporter and camera person who follow emergency workers into an apartment
building, only to discover the dark truth inside: Some of the residents are turning into monsters.
</item 73>

<item 74>
Watch great noir this Noirvember (Polygon, 2023-11-15T16:00:00+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

For some reason — blame the encroaching winter, post-Halloween boredom, or simple copycat syndrome, you be the judge — November has become a big month for
annual social-media-based collective challenges. From NaNoWriMo and NaPoWriMo to Movember and No-Shave November to, um, others, the extremely online crowd has
focused on November as a month for group events and group discussion.

For cinephiles, the fun one of the batch is Noirvember, a collective urge to watch and compare noir movies. Unlike most of these other challenges, Noirvember
doesn’t have an organizing website, a sponsor, a fundraising goal, or an established set of rules. (Though individual participants have certainly proposed
some.)
</item 74>

<item 75>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
At a tight 13 episodes, Harper’s Island knows what it’s about (killing people) and gets right to it (brutally). And yet, the beauty of Harper’s Island and its
antics is how long it’s able to sustain a levelheaded approach to a purely absurd And Then There Were None scenario, right down to how long nobody knows they’re
being picked off. Almost no death is like the last, which seems purely impractical from a serial killing perspective but makes for great TV. The episode titles
are the onomatopoeias for how people die, for Christ’s sake! It’s all very fun and twisty, as bodies and mystery continue to mount. Harper’s Island makes
slasher TV look fun and easy. More TV should be like Harper’s Island. —Zosha Millman

Oct. 13: American Horror Story: NYC

Where to watch: Hulu

I have already gone on record about how I cannot look away from the trash fire that is most seasons of American Horror Story.
</item 75>

<item 76>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
On screen, it’s Scorsese’s first true Western, filled with gorgeous vistas and Oklahoma horizons that would bring a tear to the eye of John Ford, one of
Scorsese’s many idols.

But the film is much stranger than it sounds on paper. Scorsese’s take on the material largely operates outside the text, centering the story on a peripheral
character we know little about from David Grann’s book. Miraculously, the film also has its funny elements, incorporating The Departed and The Wolf of Wall
Street’s nervy energy, featuring long and zany improvisational exchanges on grim subject matter, sudden wild swings in tone, and one major decision that should
spark more debate and differences of opinion than any narrative device Scorsese has ever employed. It’s a suspenseful, moving film with many brilliant parts.

Killers is a classic Scorsese Catholic reckoning.
</item 76>

<item 77>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
You don’t get the full gale force of this film, its pleasures and its overarching point, without Scorsese reaching back to his past work, and relying on viewers
to recognize his voice in the storytelling.

Killers of the Flower Moon

Killers of the Flower Moon is perhaps most closely related to The Aviator as a film that appears to be a recognizable, industry-friendly form of awards-season
prestige. It’s also a return to Scorsese’s core themes and characters. It’s another cast of avarice-fueled, violent white American dumbasses gaining ill-gotten
wealth and making the country incrementally worse. It’s again about those men failing up, consolidating power, and shading the country more evil.

Killers adapts a major literary work of historical true crime from a New Yorker writer. The book delves into an obscure but monstrous historical incident that
is a cosmic truth in miniature, an evil that speaks to the heart of the entire dark American project.
</item 77>

<item 78>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
— AG

In the Mouth of Madness

Director: John Carpenter

Cast: Sam Neill, Julie Carmen, Jurgen Prochnow

Where to watch: YouTube

Among the wildest movies John Carpenter has ever made (and that’s saying something), In the Mouth of Madness follows insurance investigator John Trent (Sam
Neill), who is hired to find a missing fame horror novelist. Things become increasingly unhinged as the plots of the author’s books and the various monsters
seem to invade the real world. Neill, a staple of this list, is absolutely fantastic responding to the horrors of hell, slowly becoming exactly as off-kilter as
they are. By the time the movie makes it to the third act, the door to hell is halfway open and Trent is ready to dive headfirst into the void, which is
honestly how every movie’s third act should go.

This is also the third in Carpenter’s apocalypse trilogy, which also includes two other stone-cold classics, The Thing and Prince of Darkness. They aren’t on
this list, but you should watch them anyway.
</item 78>

<item 79>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
The poster child for the misguided term “elevated horror,” and the subject of more than a few memes (particularly around telephone poles), the thing that often
gets lost about Hereditary is that it’s actually really fucking good. And it’s damn scary too.

The movie follows Annie Graham, a difficult mother of two, who just lost her mom. During the funeral service, Annie notices quite a few people are here to mourn
the mother she thought had no friends. She eventually learns this group of old people all belonged to the same bizarre semi-cult her mother did. And that’s
where the witchy stuff starts.

From there everything descends into a complicated mishmash of tightly coiled family drama, supernatural plotting, and years-old resentments, and it’s absolutely
excellent. Who’s to say which is scarier in this movie, the verbal immolation or the literal one?

Even if you’ve seen it already, you probably owe this movie a rewatch. You definitely remember that it’s good, but you probably don’t remember just how great it
really is.
</item 79>

<item 80>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Supernatural, otherworldly horrors abound throughout The Mist, but the greatest horror of all is — you guessed it — humanity itself, as seen in the way the
townspeople succumb to the temptation to scapegoat those among themselves under the influence of a local religious fanatic. The ending is a gut-punch and
sincerely one of the most chilling in any mainstream horror film of its time. If you’ve managed to go unspoiled until now, I won’t ruin the surprise, but
needless to say, it’s worth it. —TE

Night of the Living Dead

Director: George A. Romero

Cast: Duane Jones, Judith O’Dea, Marilyn Eastman

Where to watch: Max, Peacock, MGM Plus, Paramount Plus, Roku Channel

The movie that launched the modern zombie film in the United States, George A. Romero’s debut feature was written, directed, photographed, and edited by the
nascent zombie film master on a shoestring budget, which only adds to the eerie atmosphere and grounded terror.
</item 80>

<item 81>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Episodic structure lends itself well to a slowly dwindling cast, with a killer on the loose and a different death each episode. This, as Lizzie McGuire (as
Isabella the pop star) says, is what dreams are made of. And yet, show after show flubs it, because they can’t find interesting enough characters or dilemmas in
what should be an endlessly engaging premise.

But the rules are different on Harper’s Island.

The small Pacific Northwest island was home to a serial killing where Abby (Elaine Cassidy) lost her mom almost a decade ago. She only returns at the start of
the series under the most extreme of circumstances: her best friend Henry’s (Christopher Gorham) wedding. And unfortunately, the island’s deadly legacy is about
to get a whole lot worse.

The thing is: The show is a perfect low-rent masterpiece. Being from 2009, it feels like a time capsule for both bootcut jeans and miniseries.
</item 81>

<item 82>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
At its center, controversially edging Cruise’s slinky pas-de-deux with Rebecca Ferguson out of the frame, is a new, more kinetic and balletic partnership
between the star and Hayley Atwell. In the movie’s best sequences (the Rome car chase, the train carriage climax), the pair somehow blend jaw-dropping practical
stunt work with ballroom dancing, silent slapstick, and rom-com meet-cute — a perfect, fizzing cocktail of a century of cinematic sugar highs. —OW

17. The Killer

Director: David Fincher

Cast: Michael Fassbender, Tilda Swinton, Sophie Charlotte

Where to watch: Netflix

The Killer, like the assassin at its center, is difficult to pin down. It’s astonishingly gorgeous and well made, but at the same time stubbornly unflashy. It’s
bleak and violent, but at the same time hilarious and irreverent. It’s fascinated with exploring the ideas of how media shapes identity, but completely
resistant to assigning any actual meaning.
</item 82>

<item 83>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Whether it’s scenes of samurai wandering through a void of darkness by the Rajōmon gates or a dreamlike pan through a bamboo thicket overlaid as a character
ruminates over the past, the film is a gorgeous display of deft cinematic craftsmanship in service of telling a dramatic and terrifying story of love, revenge,
and regret. —TE

Oct. 18: A Wounded Fawn

Where to watch: Shudder, AMC Plus

One of 2022’s best under-the-radar horror movies takes its inspiration from an old-fashioned source: Greek mythology.

Director Travis Stevens (Jakob’s Wife) melds Greek mythic imagery with an unconventional serial killer narrative in a thrilling combination that breathes new
life into the genre. The movie follows a museum curator who goes on a date with a serial killer. She finds him out once she notices a statue, The Wrath of
Erinyes, that is in his home but shouldn’t be. From there, things get really strange.
</item 83>

<item 84>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
It just so happens that the academy is run by witches. As the facade of the school unravels, Suzy’s fellow students slowly start going missing or dropping dead
in increasingly bizarre and horrible ways.

While the plot for Suspiria is interesting, what really makes the movie great is how it looks and how it sounds. Everything about the production design, the
costumes, and the colors is eccentric in ways no other horror movie has ever matched. Couple all that with the incredible and haunting soundtrack from European
rock band Goblin, and Suspiria becomes an unforgettable horror classic that everyone should see at least once. — AG

The Texas Chain Saw Massacre

Director: Tobe Hooper

Cast: Marilyn Burns, Gunnar Hansen, Allen Danziger

Where to watch: Peacock, Shudder, AMC Plus, Tubi, Freevee

Another shoestring production gone huge, Tobe Hooper’s 1974 masterpiece made over $30 million at the box office on a budget of around $140,000.
</item 84>

<item 85>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
—JR

22. The Zone of Interest

Director: Jonathan Glazer

Cast: Christian Friedel, Sandra Hüller, Ralph Herforth

Where to watch: Theaters

The Zone of Interest is set mere feet from the walls of Auschwitz, at the home of commandant Rudolf Höss (Christian Friedel) and his family. The Höss family
builds their life in this small estate, with a fancy house, and Mrs. Höss’ (Sandra Hüller) carefully curated garden, while the horrible sounds and black smoke
of the concentration camp constantly seep over their protective walls.

Director Jonathan Glazer’s camera never really goes inside the camp, or shows the prisoners huddled there or their actual fates. Rudolf is careful to never
speak about his job while at home.
</item 85>

<item 86>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
This is not a horror movie whose horrors rely on brutality and gore — though there is certainly that and then some — but one whose apocalyptic premise provokes
both outright terror and disquieting introspective dread. —TE

18. Mission: Impossible — Dead Reckoning Part One

Director: Christopher McQuarrie

Cast: Tom Cruise, Rebecca Ferguson, Hayley Atwell

Where to watch: Digital rental/purchase

Tom Cruise loves popcorn and movies, and nobody made a better popcorn movie in 2023 than Dead Reckoning Part One. While it fell some way short of the series’
critical and commercial peak, Fallout — mistakes were made, chiefly putting “Part One” in the title — the seventh (seventh!) Mission: Impossible film is another
shockingly confident and artful action movie that delivers set-piece after astounding set-piece over a breathless two and a half hours.
</item 86>

<item 87>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Yep — along with everything else, Poor Things is also goth Barbie.

Adapted from a cult novel by the eccentric Scottish writer, illustrator, and typesetter Alasdair Gray, Poor Things reworks Frankenstein to explore themes of
feminism, sex, and social rot. Lanthimos doubles down on the baroque stylings of The Favourite to create an astonishingly visually dense film composed of
outlandish costumes, lavish sets, and fantastical painted backgrounds, often shot through woozy fish-eye lenses. It’s also, surprisingly, one of the year’s most
hilarious movies, in no small part thanks to Mark Ruffalo’s game campery and McNamara’s cleverly twisted syntax. But the movie is Stone’s. Her performance is
fearless, frank, funny, and intensely physical.
</item 87>

<item 88>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
Despite Thanksgiving Day’s heavy baggage (like Australia Day, many in the US have increasingly questioned the holiday’s ties to colonial aggression), the film’s
key creative breakthrough for Roth and Rendell came from something decidedly more contemporary: watching online “trample videos” from Black Friday shopping
sales, traditionally held the day after Thanksgiving, that started proliferating on social media around a decade ago with news reports and clips of shoppers in
a consumerist frenzy. “These Black Friday sales, they were never a thing when I was a kid. But now I know they’re even in Australia, they’re everywhere,” says
Roth, who saw fertile horror territory in the holiday’s materialistic shift. “The whole idea of Thanksgiving is you’re supposed to be thankful for what you have
and for your health, but then you just go out and kill your neighbour for a waffle iron.”
</item 88>

<item 89>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
In a weak glimmer at the back of my mind, I vaguely remember attending a Q&A screening for Cabin Fever (2002), Roth’s then feature debut, at Glebe’s now defunct
Valhalla cinema about 20 years ago. “Oh, I remember that,” Roth recalls. “I remember a kid coming up to me after, with his friend Angus, and we talked for half
an hour about how much he loved the movie. And I was doing Angus’ radio show the next day and that kid came up to me again and he’s like, ‘Yeah, I made a short
film called Saw.’ It was Leigh Whannell.” (L to R) Tomaso Sanelli, Nell Verlaque, Addison Rae, Gabriel Davenport and Jenna Warren, in trouble in Thanksgiving.
Roth has since helmed over 20 films as a director, more than double as a producer, and also appeared onscreen – notably as Sgt.
</item 89>

<item 90>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
A fun monster thriller that doubles as insightful commentary on U.S. intervention, ecological disasters, and much more, The Host is a high mark in Bong’s
impressive filmography. —PV

House

Director: Nobuhiko Obayashi

Cast: Kimiko Ikegami, Miki Jinbo, Kumiko Ohba

Where to watch: Max, Criterion Channel

Few movies are as weird and excellent as Nobuhiko Obayashi’s House.

The bizarre ghost story follows a group of school girls who take a vacation to a haunted mansion in the countryside of Japan. Everything starts off well enough,
but before long the kids are being attacked by demonic gates, getting eaten by pianos, or opening portals to hell — all with visually an inventive silliness few
movies have ever matched. House isn’t all that scary, but it is weird in all the best ways, and nothing else looks or feels like it.
</item 90>

<item 91>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
The creature design in this movie is terrific, as is the cinematography and the film’s score.

Having previously been slated for a world premiere at the 2020 Tribeca Film Festival and subsequently dumped on video-on-demand in the wake of the COVID-19
pandemic, Sputnik is exactly the kind of horror movie this list was intended to spotlight: a kind of rare gem of intellectually and viscerally stimulating
horror that otherwise goes unappreciated if not given the opportunity to shine. —TE

Suspiria

Director: Dario Argento

Cast: Jessica Harper, Stefania Casini, Flavio Bucci

Where to watch: Tubi, Kanopy

One of the best-looking movies of all time with one of the best soundtracks of all time. What’s better than that?

Dario Argento’s Suspiria tells the story of Suzy Bannion, an American dancer who moves to Germany to study at the prestigious Tanz Akademie. It just so happens
that the academy is run by witches.
</item 91>

<item 92>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 92>

<item 93>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Viggo Mortensen stars as Saul Tenser, a world-renowned performance artist who, alongside his partner Caprice (Léa Seydoux), stands on the cutting edge — both
literally and figuratively — of this cultural phenomenon. When Saul’s activities catch the attention of a mysterious group of evolutionary activists, as well as
the lascivious eye of a government employee named Timlin (Kristen Stewart), he’s forced to confront what he — and everyone else around him — is changing into,
and whether what that is can even be considered “human” anymore.

As macabre as it is moving, grotesque as it is sensuous; Crimes of the Future is an exquisite work of science fiction horror where surgery is the new sex and
our very bodies have rebelled against us for the incalculable destruction we have inflicted on the planet. It’s a film that exists in intimate conversation with
the anxieties of our present, as well as one that represents a stunning return to form for one of cinema’s most forward-thinking directors.
</item 93>

<item 94>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
After inadvertently being resurrected by a drop of blood spilled by Larry on the floor of the house’s attic, Frank seduces Julia into luring new men to the
house so that he can drain their life force and fully regain his mortal form. Surrounding this core narrative is the the story of the Lament Configuration, a
puzzle box Frank acquired before his untimely death. When solved, it conjures hellish beings known as Cenobites to the mortal plane of existence, which indulge
in hellish exercises of sadomasochistic mutilation. Easily the best and most enduring of the Hellraiser movie series, Barker’s 1987 original is a must-watch for
horror fans. —TE

Hereditary

Director: Ari Aster

Cast: Toni Collette, Alex Wolff, Milly Shapiro

Where to watch: Max

Hereditary is a victim of its own success.
</item 94>

<item 95>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
They aren’t on this list, but you should watch them anyway. — AG

Let the Right One In

Director: Tomas Alfredson

Cast: Kåre Hedebrant, Lina Leandersson, Per Ragnar

Where to watch: Hulu, Prime Video, Roku Channel, Crackle, Hoopla, Kanopy

A 12-year-old Swedish boy finds a friend in a vampire who looks roughly his age, but is actually an old vampire permanently trapped in the body of a young
child. The film is kaleidoscopic, each viewing revealing something different than the last. The first time I saw the film, I was a pessimistic college student,
and I read the central relationship as a warning about the parasitic nature of love. After college, the children’s bond reminded me of the impermanence of
youth, and why growing up is a mixed blessing. This past year, I was far more focused on the girl’s relationship with her caretaker, an older man who sacrifices
everything for her existence.
</item 95>

<item 96>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
From there, things get really strange.

Shot on 35mm, A Wounded Fawn is a gorgeous movie to behold, even before the action truly starts. Once it does, be prepared for a descent into the
phantasmagoric, with jaw-dropping visuals, eerie practical effects, and a heavy dose of Aeschylus’ Eumenides.

With fantastic performances from Sarah Lind (Jakob’s Wife) and Dropout veteran Josh Ruben (Werewolves Within) in an unsettlingly off-type role, A Wounded Fawn
is a bold new entry into the serial killer movie canon. —PV

Oct. 19: The Hole in the Ground

Where to watch: Max

Few horror tropes get as much mileage as the image of the unnatural child. Likely that’s because the idea that kids should be innocent and cheerful is baked
into so many human cultures that a child acting spooky and inhuman is a terrific cross-cultural recipe for horror. But an effective creepy-kid movie requires a
spectacular creepy kid performer.
</item 96>

<item 97>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
For such a horror tragic, the first goal is always “great kills”.

Advertisement

“Every time I make a horror movie, it’s like a badge of honour for me,” says Roth. “It’s like, this is my chance to make a slasher film, you know? I grew up
with Freddie, Jason, Michael Myers, Chucky – I loved those movies so much – and in the ’90s, we had Ghostface and other slashers that were overlooked, like Mute
Witness (1995) which is one of my favourites. I just thought, well, it’s time for a new slasher. I want a new killer in town, so let’s create another one.” Roth
has been horror’s most provocative maestro for decades now, a filmmaker who finds a sinister glee in pushing the envelope – it was his film Hostel (2005), after
all, that spawned the term “torture porn”.
</item 97>

<item 98>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
And when they find Dracula instead of gold doubloons or whatever, they unleash hell. Overacted, canted-angled, seven-string-guitar-plucking HELL. Luckily, as
Dracula hunts down local college student Mary Van Helsing (Justine Waddell), with whom he already shares a psychic connection, Mary’s dad’s new vampire-hunter
assistant Simon (young Jonny Lee Miller!) is on his tail.

Butler, never more a heartthrob, plays Dracula in a mesmerizing, baroque manner; think Nicolas Cage doing Dracula if this year’s Renfield was emo
turn-of-the-millennium trash. And he’s constantly biting unsuspecting B-list actors to add to his army of hot people, who fight the heroes in multiple
obligatory scenes of wire-fu. Writer-director Patrick Lussier cuts it all up like it’s the video for “Freak on a Leash,” and, well, objectively, it’s quite
unlike most horror movies you can watch today!
</item 98>

<item 99>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Enjoyment of Dracula 2000 may vary depending on a tolerance for Hot Topic goofs, but if you don’t catch up with it, you can’t enjoy Lussier’s sequel, Dracula
II: Ascension, starring Jason Scott Lee as a martial-arts-fighting priest who kicks Dracula’s ass! —Matt Patches

Oct. 7: Prince of Darkness

Where to watch: Peacock

There aren’t enough movies about the end of the world. Sure, there are plenty of movies about preventing catastrophe at that scale, but rarely do they have the
follow-through to truly get existentially terrifying. Thankfully, John Carpenter is no coward, and he made three movies about different kinds of apocalypses.
But while The Thing is the best known, and In the Mouth of Madness is the zaniest, Prince of Darkness might be the scariest of the trilogy.

Prince of Darkness follows a group of college researchers who are sent to study a strange canister found in the basement of a church.
</item 99>

<item 100>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Very loosely based on Argento’s own experience directing a failed production of Verdi’s Macbeth, Opera is a sumptuous and suspenseful slasher that holds the
viewer’s attention and absolutely refuses to let go. Like Betty, one feels compelled to watch this macabre display of ritualistic horror play out to its
conclusion in a desperate search of answers. Fortunately, unlike Betty, you won’t have to worry about losing your eyes if you find yourself overwhelmed by the
frights. —TE

Oct. 29: House of 1000 Corpses

Where to watch: AMC Plus, Pluto TV, Tubi

House of 1000 Corpses may be the true answer to the question “What is the best The Texas Chain Saw Massacre sequel?”

The movie follows a group of teens who are putting together a book on roadside attractions when they stumble upon a serial killer-themed rest stop run by a
weirdo. After their strange encounter, the kids set off on the road, only for their car to break down a few miles later.
</item 100>

<item 101>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
(If you can get past the Frankenstein-ification of the boroughs, that is. RIP Chelsea.)

There are hints of greater thematic aspirations within Spider-Man 2. Questions about mass incarceration, recidivism, and reintegration into society for formerly
incarcerated people; worries about the surveillance state and what we give up when we engage with modern technology. These things appear, however fleetingly, in
Spider-Man 2, but there isn’t enough time to elaborate on any single one in the unrelenting march of set-piece after glorious set-piece.

But I’m glad they’re there, anyway. Because if we’re going to retell a story, we ought to retell it anew. Canons were made to be broken, and Spider-Man 2 swings
in that direction. With a sequel teed up by the game’s final act, I’m eager to see where Insomniac goes with that momentum. Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct.
</item 101>

<item 102>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
As the interminable night drags on, with hours morphing into days morphing into weeks morphing into months of penumbral isolation, the child grows more fearful
and feral, resorting to increasingly more desperate acts of disobedience in hopes of rousing their mother from sleep. This effort, however, is ultimately proven
to be in vain.

Heck circles the same rough ideas and themes of Skinamarink to different effect, channeling the vulnerability of a child and the horror of abandonment and
neglect to create an experimental horror experience that demands the audience’s full attention. It’s a fascinating companion to Skinamarink that shows just how
far Ball has come as a director honing in on this particular strain of horror, and makes it all the more intriguing to speculate on what he might conjure up
next. —TE

Oct. 12: Harper’s Island

Where to watch: Available to purchase on Amazon, Apple, and Vudu

In theory, slasher TV should be easier to pull off.
</item 102>

<item 103>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
In the presence of imminent horror, our first instinct is to scramble for answers and, in the absence of any to be found, our second instinct is to search for a
means of escape. Through a captivating lead performance and deft sound design, Egan delivers a gripping horror story in just under 10 minutes. —TE

Oct. 26: The Texas Chainsaw Massacre 2

Where to watch: Max

The Texas Chain Saw Massacre is a nauseating smoothie of rural horror, outré indie experimentation, and wannabe snuff film. Its murders aren’t real, but you’d
be forgiven for being convinced the film’s actors are in genuine trouble; from the budget film stock to the filthy sets, it all feels… off. The result is not
just a great horror flick, but a monumental work that originated many tropes of its genre and, most recently, earned a coveted spot in the Sight and Sound list
of the greatest films of all time.

The Texas Chainsaw Massacre 2 is nothing like that.
</item 103>

<item 104>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
The Texas Chainsaw Massacre 2 is nothing like that. You won’t see its name in a film school syllabus, and the films it inspired can be counted on one hand.
Nonetheless, there’s something commendable about the gall of Tobe Hooper, the original Texas Chain Saw director, returning to his series with the energy of a
middle-aged man on his first ayahuasca retreat.

Leatherface gets in a high-speed car battle, eventually standing on the roof of a speeding sedan. Dennis Hopper dual-wields chainsaws. A radio station office is
obliterated like it’s a novelty rage room. Sometimes you want a steak, and sometimes you want a hamburger. Texas Chainsaw Massacre 2 is a damn juicy burger. —CP

Oct. 27: Possessor

Where to watch: Hulu

My first Brandon Cronenberg (yes, David’s son) movie was Infinity Pool, his latest messed-up meditation on the rich and powerful.
</item 104>

<item 105>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Set during 1983 at the height of Cold War tensions, Sputnik (which for your information is Russian for “fellow traveler”) centers on Tatyana (Oskana Akinshina),
an uncompromising young psychiatrist with a staunch attitude with regard to the ends justifying the means. Tatyana is recruited by the Soviet military to treat
Konstantin (Pyotr Fyodorov), a wounded cosmonaut and the lone survivor of a mysterious satellite crash. Only upon arriving at the remote hospital facility
housing the patient and interacting with him does Tatyana come to realize the horrifying truth: Konstantin did not in fact return from space alone; rather, his
body has now become the unwitting host to an organism unlike anything seen on Earth. Caught between her duty to study the creature and her desire to save
Konstantin from further harm, Tatyana must make a hard decision upon which the very survival of all humanity may rest.
</item 105>

<item 106>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
“[Co-writer] Jeff Rendell and I, we grew up in Massachusetts, which is the birthplace of Thanksgiving; it’s a huge deal there and in school it’s really shoved
down your throat – you go to these pilgrim recreation villages, there’s a school play, a parade…” Roth explains. “So growing up we always thought, ‘Why isn’t
there a Thanksgiving slasher film?’ Grindhouse gave us the opportunity to try out all the kills we’d already had floating around in our heads.” A
pilgrim-inspired killer terrorises Plymouth, Massachusetts in Thanksgiving – his name is John Carver. Over the years, the resulting trailer – campy and explicit
and horrific as it was – came to be touted by genre aficionados as “the best horror movie never made”. Well, until now. “It’s really down to the fans, badgering
me year after year,” Roth jokes of how Thanksgiving came to be a real movie.
</item 106>

<item 107>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
The story — an American ballerina who moves to Germany to attend a prestigious ballet company, only to be greeted by a series of murders and a supernatural
mystery — is a vessel for Argento’s craft, featuring some of his boldest visuals and some truly nauseating body horror.

So how, then, did Luca Guadagnino do the impossible, creating its contemporary equal?

He cast Tilda Swinton in multiple roles and Mia Goth to do the Mia Goth thing. For cinematography, he brought on Sayombhu Mukdeeprom, known for Guadagnino’s own
Call Me By Your Name, but also Apichatpong Weerasethakul’s seminal indie films Uncle Boonmee Who Can Recall His Past Lives and Memoria. And for the score: Thom
Yorke. Yes, Radiohead Thom Yorke.
</item 107>

<item 108>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
What makes Abramenko’s debut so compelling is how it takes the basic premise of the “trolley problem” thought experiment and twists it repeatedly (and
successfully) to dramatic emotional effect. Akinshina (The Bourne Supremacy) delivers a convincing and compelling performance as Tatyana, a woman forced to
confront and overcome the uncompromising attitude that had once assured her success but now threatens to endanger not only another man’s life, but potentially
the lives of everyone on the planet along with her own soul. Fyodorov, for his own part, delivers a sympathetically complex (and on occasion, implicitly
sinister) performance as Konstantin, a Russian “hero” torn between his perceived duty to his country and his emotional obligation to a loved one he all but
abandoned before embarking on his most recent mission. The creature design in this movie is terrific, as is the cinematography and the film’s score.
</item 108>

<item 109>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
It’s evidence DiCaprio hasn’t “just” been a muse and face on the posters; he’s had a say in deciding what projects Scorsese has taken on, and has even made
significant decisions in shaping Scorsese’s stories. (Scorsese entirely reimagined Killers of the Flower Moon after DiCaprio offered notes on an early draft of
the script, including shifting focus to a different main character and moving DiCaprio into that role.)

For certain older filmmakers — say, Clint Eastwood — aging has meant settling for more routine and less challenging stories and shots, on a tight production
schedule. Scorsese went in the other direction. From the outside, The Departed appears to be a cynical, domestic remake of a Hong Kong cops-and-robbers
shootout. But Scorsese makes it his own and breathes bizarre life and energy into it. It contains the continuity errors, quick cutting, both rhythmic and
arrhythmic needle bombs, and goofball humor his movies hadn’t featured since Goodfellas.
</item 109>

<item 110>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
gang. Scooby, Shaggy, Fred, Velma, and Daphne set off in the Mystery Machine to the remote woods of Casper County. The movie is filmed in the same documentary
style that The Blair Witch Project made iconic, and mostly inserts the gang into live-action locations like real woods or a real town where they interview
locals.

The project was originally created as a bumper to bookend segments of a 1999 Scooby-Doo marathon (just a few months after the movie it was based on was
released), but after Cartoon Network saw what the creators put together, it wisely decided to re-air the short segments end-to-end as a movie.

The Scooby-Doo Project not only stands alongside the original Blair Witch as an impressive and loving parody, but also as a similarly unnerving found-footage
horror movie.
</item 110>

<item 111>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
"The victims were left with night terrors, suicidal ideation, despair — and one man was impaled with chicken bones in his leg that flew across the kitchen," he
said.

"Stay away from all forms of occult practices — and stay close to God."

"Once the deliverance prayers were prayed, and the participants renounced all participation with the demons, the demonic activity ceased," he also said.

"Whenever we seek to engage demons, we move away from the One True God," said Reehil.

CLICK HERE TO GET THE FOX NEWS APP

Added the priest, "Stay away from all forms of occult practices — and stay close to God."

For more Lifestyle articles, visit www.foxnews.com/lifestyle.
</item 111>

<item 112>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
With Juliette Lewis, Melanie Lynskey and Christina Ricci among the survivors, the story is a mix of supernatural menace, black comedy, teenage adversity, and
deeply expressed trauma. It’s coming to Netflix after two years on Paramount+ and it’s a can’t-look-away binge just waiting to happen. When the history of the
high-concept Hollywood blockbuster is written, Zack Snyder’s name will be prominent – for better or worse. Snyder is responsible for 300, Man of Steel, and most
of Justice League, and having come to Netflix for the tepid zombie heist movie Army of the Dead he’s doubling down with Rebel Moon: Part One – A Child of Fire
(December 22).
</item 112>

<item 113>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
The canister is filled with some kind of liquid that defies science, and when it starts to get released, a strange evil seems to come into the world with it.

This is Carpenter at his most ambitious. While most of this movie is set in just one building, all manner of horror makes its way inside. There are people made
of bugs, horrific zombies, an extradimensional Satan, and things even worse to behold. The entire movie is an onslaught of creepy, skin-crawling images, all
built out of a unique mythology about the relationship between good and evil that underpins the world. And, most importantly, after this parade of horrors seems
to come to an end, Carpenter saves Prince of Darkness’ biggest, weirdest, most dreadful scare for last. —Austen Goslin

Oct. 8: Gravity Falls - Northwest Mansion Mystery

Where to watch: Hulu, Disney Plus (season 2, episode 10)

The more time that has passed since Gravity Falls concluded, the more miraculous it feels in hindsight.
</item 113>

<item 114>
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
</item 114>

<item 115>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
But fans see a lot of nuance within that formula, as Anderson’s voice (especially his sense of humor) develops from film to film.

In Asteroid City, his ridiculously meta story-within-a-story sci-fi film about an alien encounter, that voice hones in on the question of art and creativity —
who it’s for, what it brings the artist and the audience, why any form of recognition or acclaim is good enough for one creator while another strains to find
connection and resonance in their work. It’s the kind of film that moves so quickly, and with so little attempt to hold the audience’s hands and tell them what
to feel, that it takes some work to scratch the surface.

But it’s worth diving into the movie’s connections and themes, as a who’s who of actors — many from Anderson’s usual stable, and some debuting here — bounce off
each other, looking for meaning in an isolated desert setting.
</item 115>

<item 116>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
—Petrana Radulovic

45. The Origin of Evil

Director: Sébastien Marnier

Cast: Laure Calamy, Suzanne Clément, Dominique Blanc

Where to watch: Digital rental/purchase

This French thriller is the kind of twisty story that’s hard to sum up in any way without giving something away, but that’s part of the appeal. Sébastien
Marnier, director of the shocking 2018 prep school thriller School’s Out, steers The Origin of Evil away from a neo-noir tone, even though the plot is pure
noir, right down to the character types. When a woman (Laure Calamy) insinuates herself into a rich family, claiming she’s a lost daughter to the patriarch,
Serge (Jacques Weber), viewers will suspect she has more of an agenda than she’s letting on. But Serge and the rest of his caustic family members have agendas
too.
</item 116>

<item 117>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
He’s blazing new trails and adding new layers to his style. Remarkably, getting the control that eluded him when he was younger has made his films more
consistently collaborative and creative, more fluid and alive than he was often allowed to be prior to the 2000s. He has the earned confidence of an artist who
has spent a lifetime in film and knows he’ll be able to find something great in post. His late period has only added to his legend. That should give Tarantino
cause to reconsider — alongside any artist or critic who thinks the creative spark has an expiration date.
</item 117>

<item 118>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Ezequiel Rodríguez gives a mesmerizing performance as Argentinian farmer Pablo, a man estranged from his wife and in denial about his own responsibilities. When
a demonic presence starts stalking his rural county, he runs to his ex-wife and the city, and brings the curse along with him. It’s a shocking film that crosses
lines in unusual ways for a horror film (particularly around horrors visited on children and animals), but what really makes it land is how well realized all
the human drama is, more so than the demon drama. —TR

32. Polite Society

Director: Nida Manzoor

Cast: Priya Kansara, Ritu Arya, Nimra Bucha

Where to watch: Prime Video, or for digital rental/purchase

Ria (Priya Kansara) dreams of being a stuntwoman and loves her sister deeply.
</item 118>

<item 119>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Hereditary is elegantly creepy, right up until the point that it becomes terrifying. You can’t really ask any more from a horror movie than that. —Austen Goslin

The Host

Director: Bong Joon-ho

Cast: Song Kang-ho, Byun Hee-bong, Park Hae-il

Where to watch: Max, Roku Channel, Hoopla, Kanopy

The Host was Bong Joon-ho’s follow-up to the smash success serial killer drama Memories of Murder. A critical and commercial success, it was the
highest-grossing South Korean film ever after its release and won Best Film at the Asian Film Awards and the Blue Dragon Film Awards.

Years after chemicals are dumped into the Han River, a huge mutated fish monster emerges and kidnaps a young girl. Her father (Song Kang-ho) sets out to find
and rescue her, before being kidnapped by the American scientists responsible for its existence. A fun monster thriller that doubles as insightful commentary on
U.S.
</item 119>

<item 120>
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
</item 120>

<item 121>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
With this setup, The Good Fight endeavored to tell the story of Trump-era America as it was written, and while it had its blind spots, it often did a better job
of it than most cable news networks, telling unflinching stories about race in America, right-wing internet trolls, and the outrage economy that drives culture
wars. But it was also one of the most inventive shows on television — any given episode could have animated musical segments explaining geopolitics, stories
about a secret court that Mandy Patinkin runs like a game show, or a cutaway gag ruminating on whether or not Jeffrey Epstein had his penis frozen for
preservation. In this, it was the Star Trek of legal dramas, always different, full of ideas, and gloriously messy. —Joshua Rivera

Also good: Star Trek: Strange New Worlds, the best of a stellar crop of new Star Trek shows.
</item 121>

<item 122>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
The DC Extended Universe, as DC Comics’ movie and TV line was originally called, has gone through some major growing pains since it launched with Zack Snyder’s
Man of Steel in 2013. Looking for ways to compete with Marvel Comics’ massively popular Marvel Cinematic Universe, DC has repeatedly switched tracks and tactics
on the DCEU, sometimes steering toward a single interconnected universe, then backtracking into a more director-driven plan where movies like Todd Phillips’
Joker could be made without fitting into any specific previous continuity.

In 2023, the Snyderverse is coming to an end, slowly rolling to a halt with movies like Shazam! Fury of the Gods, The Flash, and Blue Beetle, all leading up to
the grand finale of Aquaman and the Lost Kingdom. Once the last bits of the DCEU make their way to theaters, it will be time to usher in a new era of DC movies.
</item 122>

<item 123>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Set squarely in the zombie-craze of the mid-2000s, [REC]’s undead creatures owe quite a bit to the raving cannibal infected of 28 Days Later, but the Spanish
movie’s flesh-eaters are quite a bit creepier and more disturbed than their predecessors. While many found-footage movies obscure their scariest moments, [REC]
uses the format to enhance its creeping dread and drag out the character’s slow careful exploration of the apartment building, ramping the tension up to 11 just
in time for the downright terrifying finale. — AG

Sputnik

Director: Egor Abramenko

Cast: Oksana Akinshina, Fedor Bondarchuk, Pyotr Fyodorov

Where to watch: Hulu

If you’re hungry for a great piece of contemporary Russian sci-fi horror (i.e., something not directed by either Andrei Tarkovsky or Yakov Protazanov), then
Egor Abramenko’s 2020 directorial debut is just the film you’re looking for.
</item 123>

<item 124>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 124>

<item 125>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
One of the buzziest and most controversial movies of the year, don’t mistake it for an empty vehicle for controversy; How to Blow Up a Pipeline is a thoughtful,
masterful work that weaves in the principles of what makes heist thrillers fun to great effect. 2023 has had many great movies, but none feel as urgent and
timely as this one. —PV

4. Killers of the Flower Moon

Director: Martin Scorsese

Cast: Leonardo DiCaprio, Lily Gladstone, Robert De Niro

Where to watch: Theaters, or for digital rental/purchase

Ernest Burkhart loves money. It’s one of the first things he says when he arrives in Oklahoma, fresh off the Great War’s killing fields and into the arms of his
manipulative uncle, William Hale. Together, they will help turn this land, home of the Osage Nation, into another killing field. For 206 minutes, we will watch
them.

Killers of the Flower Moon is an act of lamentation.
</item 125>

<item 126>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Rose brings Sharon to the town in a last-ditch attempt to find answers, but things go horribly wrong when the fog-shrouded town seems to transport them (along
with police officer Cybil Bennett) to a new monstrous dimension. Meanwhile, after the mother and daughter have been gone for a few hours, Rose’s husband,
Christopher, sets off to Silent Hill to find his family.

Inside the town is where Silent Hill takes the most inspiration from the video game series it’s based on. Some of Silent Hill’s most recognizable enemies and
monsters show up, chasing Cybil, Sharon, and Rose through the town and eventually into the iconic Pyramid Head. These segments are impressively scary, and
steeped in the dreadful atmosphere that made the games famous.

But even beyond the terrifying town itself, the best part of Silent Hill comes when Christopher arrives. Rather than managing to find his family, all he finds
is an abandoned mining town.
</item 126>

<item 127>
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
</item 127>

<item 128>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Lovecraft and the anti-consumerist allegories of George A. Romero. The horrors hold up over 50 years after it was first released, and with just the right
combination of inadvertent silliness and legitimate terror, Messiah of Evil is a satisfying watch and an excellent start to a month of horrors. —Toussaint Egan

Oct. 2: Ginger Snaps

Where to watch: Criterion Channel, Shudder, Peacock, Vudu, Tubi, Freevee, Plex

There’s a sizable hole in the monster movie canon: There just aren’t enough good werewolf movies! Ginger Snaps is here to fix that. And if you love Jennifer’s
Body, you’re in for a bloody treat.

Directed by future Orphan Black co-creator John Fawcett, Ginger Snaps is a delightfully gruesome story about two sisters. One of them has gotten her period for
the first time, and is turned into a werewolf shortly after. Things get messy, fast.
</item 128>

<item 129>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
“In the rehearsal process with the cast, or getting ready to do a scare scene, I want to give them the room to go off-script a bit until we find something
interesting, and that’s all from my personal experience as an actor.”

Advertisement
</item 129>

<item 130>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
The opening scenes of crazed shoppers pressed up against the jagged glass of the mall also evokes images from the US’s January 6 riots, while later scenes in
which armed school students are anxiously and awkwardly forced to defend themselves against a crazed killer feel like they’re engaging with the US’s feverish
gun control rhetoric. When I question Roth about the symbolism, he spiritually, if not literally, rolls his eyes. Director Eli Roth sees franchise potential in
his remarkably fun new slasher flick. “Look, I want it to be where we’re in the world of the movie, we’re not in the real world. I want people to escape into a
rollercoaster ride and have a fun time with the movie. But certainly, if you want to write a film school thesis about it, everything’s there,” he says. For such
a horror tragic, the first goal is always “great kills”.
</item 130>

<item 131>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
That film essentially birthed an entire genre of filmic language, but The Departed goes a step beyond the original. It was constantly being rewritten and
adjusted with the actors on the fly. The result was exhilarating seat-of-the-pants filmmaking that Scorsese and his longtime creative partner, editor Thelma
Schoonmaker, wrangled into a coherent film.

Scorsese brought this cokey, maximalist energy to The Wolf of Wall Street, a pointed comedy as wildly, masterfully off the rails and improvisational as anything
he’s ever done. (Jonah Hill perhaps smuggled in a touch of Judd Apatow’s “Keep the camera rolling” ethos.) You can feel a healthy dose of Scorsese’s
established-filmmaker confidence (and a touch of “Eh, why not? Fuck it!” thinking) as DiCaprio’s Ferrari changes color mid-narration during a highway blowjob,
and when DiCaprio addresses the camera directly, urging the audience not to worry about specific plot points.
</item 131>

<item 132>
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
</item 132>

<item 133>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Instead, he made Malignant, a high-emotion giallo stuffed into dingy ’90s direct-to-video pastiche like some kind of horror-movie turducken. Wan pulls back the
layers in an almost tedious fashion: The pregnant Madison (Annabelle Wallis) is first the victim of domestic abuse, then she encounters another killer, and then
she starts dealing with psychotic episodes tied to her childhood imaginary friend Gabriel, and theeeeen it’s revealed… Well, please go behold it.

Strung together with a melodramatic cover of The Pixies’ “Where Is My Mind,” reveling in horror tropes to the point of parody, the final twists of Malignant are
some of the most gratifying lunacy of the year, and the acrobatic actor Marina Mazepa brings it all home in a display of gruesome ballet. I won’t explain
anything more out of fear of spoilers — just get on the Malignant train. Wan put his dream (nightmare?) on screen for us all to enjoy.
</item 133>

<item 134>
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
</item 134>

<item 135>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
An unsettling tale about a plastic surgeon (played by Pierre Brasseur) who kidnaps young women and performs surgery on them to try and find a face replacement
for his daughter (Édith Scob), Eyes Without a Face is equal parts haunting and beautiful. Scob’s iconic face mask in the movie was later referenced in her role
in the also-excellent Holy Motors many decades later. —PV

Hellraiser

Director: Clive Barker

Cast: Andrew Robinson, Clare Higgins, Ashley Laurence

Where to watch: Prime Video, AMC+, Shudder, Tubi, Pluto, Hoopla

Clive Barker’s 1987 directorial debut adapts his 1986 novella The Hellbound Heart to tell the story of Larry (Andrew Robinson) and Julia Cotton (Clare Higgins).
The Cottons are a married couple who move into the home of Larry’s recently deceased brother, Frank (Sean Chapman), with whom Julia had a previous affair.
</item 135>

<item 136>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
“Guilt-tripping and shaming me, it really works.” In a metatextual flip that cheekily ribs Hollywood’s predictability, this Thanksgiving is framed as a
modern-day reboot of the lost slasher film that was featured in the fake movie trailer. There’s a killer on the loose in modern-day Plymouth, and he’s got an
axe, a wrath and a creepy mask of the first US settlement’s first governor. Wonderfully, his name was John Carver. “I mean, when history hands you a gift like
that, how do you not use it?” jokes Roth. “It’s a perfect slasher villain name and he was real, the governor on the Mayflower!”
</item 136>

<item 137>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Sound of Freedom

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Crime thriller

Run time: 2h 11m

Director: Alejandro Gómez Monteverde

Cast: Jim Caviezel, Mira Sorvino, Bill Camp

One of the most surprising (and controversial) box-office hits of the year, Sound of Freedom purports to be a true story about stopping child trafficking. The
truth is much more complicated than that.
</item 137>

<item 138>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—PV

Oct. 31: The Exorcist III

Where to watch: Prime Video, Criterion Channel

Nearly 50 years since it was first released in theaters, William Friedkin’s The Exorcist has withstood the test of time as one of the most terrifying and
influential horror films in American cinema. The sequel that came closest to capturing that same lightning in a bottle is The Exorcist III, written and directed
by William Peter Blatty, the original screenwriter of the first film and author of the novel on which it was based.

When a series of gruesome murders matching the modus operandi of an infamous serial killer begins to terrorize the city of Georgetown, Lt. William F. Kinderman
(George C. Scott) investigates the psych ward of a local hospital in search of leads. Confronted with a suspect whose appearance matches that of his late friend
Father Damien Karras, Kinderman finds himself thrust into a battle for his very soul as he confronts an evil beyond his comprehension.
</item 138>

<item 139>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
3, Nimona, The Starling Girl, Thanksgiving, Guy Ritchie’s The Covenant, The Eight Mountains, The Roundup: No Way Out, The Royal Hotel, Red, White & Royal Blue,
Blue Jean, The Venture Bros.: Radiant Is the Blood of the Baboon Heart, Quiz Lady, Air, Elemental, Extraction 2, Fair Play, Metalocalypse: Army of the Doomstar,
A Haunting in Venice, Fast X, You Hurt My Feelings, The Super Mario Bros. Movie, No One Will Save You, Monster, The Pigeon Tunnel, The Caine Mutiny
Court-Martial, Ant-Man and the Wasp: Quantumania, American Fiction, Maestro, Saw X, Maaveeran, The Creator, The Blackening, The Marvels, Afire, Kandahar,
Crater, Dark Harvest, Ernest & Celestine: A Trip to Gibberitia, Indiana Jones and the Dial of Destiny

Top 50

50.
</item 139>

<item 140>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The Holdovers is full of sudden twists, mostly backstory reveals suitable for a particularly startling stage play. But the real surprise is how personal and
specific it becomes, and excellent writing and acting help it dodge the expected parameters for this kind of story. Eventually, it settles into a three-hander
between Professor Hunham (Giamatti), his troubled adolescent student Angus (Dominic Sessa, in an intense star-making performance), and Mary (Da’Vine Joy
Randolph), the school’s head cook, an older Black woman mourning her son’s recent death in the military.

All three of these characters get room to develop and reveal themselves, and they’re all handled with sensitivity and real warmth that goes far beyond the usual
sentimental holiday feel-good fare. (If anything, this is a pretty dark story, and not in a laughable Bad Santa kind of way.) It’s a beautifully calibrated,
touching drama about starting over when there’s no other choice available. —TR

2.
</item 140>

<item 141>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Again, every kid is different, but generally speaking, that 12 or 13 age cutoff is probably about right.

Wasn’t there already a horror movie about evil animatronics?

Yes! Five Nights at Freddy’s took so long to get the movie treatment that it was actually lapped by a spirited knockoff. Willy’s Wonderland doesn’t have nearly
so much lore as the FNAF games, but its premise is basically One Night at Cage’s, with Nicolas Cage playing a man hired to serve as an overnight janitor at a
haunted Chuck E. Cheese-type location. As expected, the interesting element of the movie is Cage’s performance — especially because it’s entirely dialogue-free,
muting one of Cage’s most distinctive features as an actor.

The novelty isn’t quite enough for Willy’s Wonderland to reach the upper echelon of Cage’s last decade, but hardcore fans of either the actor or the concept
might enjoy the strange combination of a unique movie-star brand with an off-brand version of the famous game series.
</item 141>

<item 142>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—PV

Oct. 15: The Neon Demon

Where to watch: Prime Video, Hoopla, Freevee

Modeling is a cutthroat industry, and that goes double in Drive director Nicolas Winding Refn’s 2016 horror movie The Neon Demon.

The movie follows Elle Fanning as Jesse, a young model who just moved to Los Angeles and quickly gets taken under the wing of makeup artist Ruby (Jena Malone).
As Jesse becomes more successful as a model, she meets various members of the industry who are willing to part the seas for her even as she makes enemies who
get caught up in a wake she unknowingly creates. Even when people are being nice to her, no one lets Jesse pass without making it clear they’re jealous of her
beauty and curious about what she can give them… or that they can take from her.

Here, like in Drive, Refn’s version of LA is soaked in dread and seediness in every corner.
</item 142>

<item 143>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Faking her death and confining her to the grounds of his mansion, Génessier devises a desperate and horrifying scheme: Perform a series of skin grafts to repair
Christiane’s face using the faces of abducted women who resemble her. With the failure of each attempt, the body count begins to rise, prompting the authorities
to mount a desperate manhunt to apprehend the culprit. In the midst of all of this, Christiane herself grows tired of her father’s obsession, wishing instead to
reunite with her lover Jacques and resume her life.

Fantastical and atmospheric, Eyes Without a Face is a beautiful horror thriller with masterful cinematography courtesy of Eugen Schüfftan (who previously worked
on Fritz Lang’s Metropolis) and a memorable score composed by Maurice-Alexis Jarre, who would later go on to win an Academy Award for his work on Lawrence of
Arabia. If you’re looking for an intelligent and gorgeous horror movie that still manages to dabble in its share of gore, Georges Franju’s masterpiece is a
must-watch.
</item 143>

<item 144>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
We don’t dig into the considerable lore behind FNAF here — there are endless YouTube videos for that. We’re mostly talking about who this film is for and what
to expect.

Does Five Nights at Freddy’s have a post-credits scene?

Yes. More specifically, it has a brief mid-credits scene that rolls less than a minute after the initial cut to black. It isn’t integral to the movie’s lore,
and doesn’t feel like a sequel tease, though it certainly could be elaborated on in a sequel. It’s more of a comic scene involving YouTuber and horror-game
aficionado Cory DeVante “CoryxKenshin” Williams, though he doesn’t seem to be playing himself. But as far as a true post-credits scene that actually plays at
the tail end of the credit roll, Five Nights at Freddy’s doesn’t have one — just a brief, not especially exciting audio-only Easter egg.

Can you enjoy Five Nights at Freddy’s if you haven’t played the games?
</item 144>

<item 145>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
It’s not always done effectively, but in NYC, Murphy and the writers heighten the foreboding terror of being alone in a city of millions, of feeling helpless in
a crowded room, of knowing that there’s something out to get you but not being able to do anything about that.

The whole season is surprisingly subdued for AHS (yes, even with the sex cages), and it builds up to a painfully poignant finale scene where, for 10 minutes set
to Kraftwerk’s “Radioactivity,” one of the main characters wordlessly trudges through the next 10 years of his life, watching everyone around him slowly succumb
to AIDS, as horror and reality blend together. —Petrana Radulovic

Oct. 14: Cat People

Where to watch: Max

Want to be a smarter horror fan this October? Watch the movie that originated the modern jump scare, and then impress people at Halloween parties with this
knowledge.
</item 145>

<item 146>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
The movie follows a group of friends who find themselves hunted by a family of cannibals in the middle of Texas, and is a chilling, violent fever dream that
permanently lodges itself in the minds of those who watch it.

Eight films have followed, including a Netflix version in 2022, but the original stands out as an unhinged encapsulation of pure chaos and terror. At a tight 83
minutes, the original Texas Chain Saw Massacre is well worth the small time investment to catch up on one of the most influential horror movies ever made. —PV

The Thing

Director: John Carpenter

Cast: Kurt Russell, Wilford Brimley, Keith David

Where to watch: Peacock

John Carpenter’s postmodern creature feature takes the idea of alien monsters and makes them simultaneously more recognizable and more gross and unworldly than
in any other movie in history. The Thing, the second adaptation of the excellent novella Who Goes There?, remains thrilling, terrifying, and absolutely
disgusting more than 40 years after its release.
</item 146>

<item 147>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
But last season really solidified the reason I even watched the show in the first place. Namely, when AHS is good, it’s really good.

AHS: NYC opens up with a serial killer on the prowl. That, coupled with the leather-clad spectral figure that seems to be haunting the main characters, seems
like it’s just typical AHS schlock. But it’s so much more than that. Yes, there is a serial killer who uncannily resembles Jeffrey Dahmer, and the scenes where
he stalks and tortures his victims are pretty scary. And yes, there is a leather daddy ghost that has no name or face. And yes, there’s a lot of dubiously
consensual BDSM scenes. But the real horror comes from the powerlessness of the queer community in the face of the AIDS crisis.

Creator Ryan Murphy builds this overwhelming, inescapable sense of dread. All AHS seasons hinge on their titular premise, which, more often than not, is a
location.
</item 147>

<item 148>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
With electrifying fight sequences and powerful lead performances, Creed III is a knockout sports drama that combines anime-inspired choreography with a powerful
narrative about strained relationships and redemption. —TE

41. Infinity Pool

Director: Brandon Cronenberg

Cast: Alexander Skarsgård, Mia Goth, Cleopatra Coleman

Where to watch: Hulu, or for digital rental/purchase

Death doesn’t have to be real in the world of Infinity Pool — at least, not if you’re rich enough to turn it into a fun night out. Director Brandon Cronenberg’s
(2020’s stellar Possessor) third film gazes into the bizarre void of identity and wonders what happens when it gazes back. Infinity Pool is queasy and
fascinating, and perhaps 2023’s most nihilistic view of wealth. But the real selling point are the go-for-broke central performances by Mia Goth and Alexander
Skarsgård. —Austen Goslin

40.
</item 148>

<item 149>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
This is why it made our list of the best Blu-rays of 2023.

But reader, while I’m one of those sickos who obsesses over video resolution and bitrate, I’ll be honest: You don’t need the fanciest version of Creepshow to
enjoy its comedic chills. In fact, the most aesthetically harmonious format might be a poorly treated VHS tape that recorded the film off TBS in the mid-1990s.

Horror anthologies have most recently been used to condense as much terror into a tiny package, like chugging a shot glass of hot sauce. Creepshow is a
throwback to a softer, more leisurely style of horror — a middle ground between the plodding tinglers of Poe and contemporary slashers.

Plus, Stephen King performs a one-person show as a hillbilly. So like, that should be enough. —Chris Plante

Oct. 4: Pulse

Where to watch: Prime Video

What if technology could be used to communicate with the dead?
</item 149>

<item 150>
Watch great noir this Noirvember (Polygon, 2023-11-15T16:00:00+00:00)
But the thing undoubtedly works — it’s a haunting movie about the unluckiest man in the universe, and Ulmer’s striking images (and an unforgettable performance
by Ann Savage) through his evocative use of lighting paint a stark picture of an uncaring world. —Pete Volk

Sudden Fear (1952)

Director: David Miller

Where to watch: Streaming free with ads on Tubi, and free with a library card on Kanopy. Rentable on Amazon, Vudu, Apple

If you’ve never seen young Jack Palance and his startling cheekbones in a ’50s movie, this crime-and-seduction drama is worth it for that alone. But the real
star of the show is Joan Crawford, in a particularly fantastic performance as a successful, wealthy playwright who winds up on both ends of a revenge scheme.
</item 150>

<item 151>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
If you do know Żuławski’s name, it’s likely for his 1981 psychological horror film Possession, a film whose cult status among horror connoisseurs has only been
amplified in the decades since its release by its difficulty to obtain on physical media or to view online. Fortunately for everyone, that’s no longer the case.

Set in Cold War-era West Berlin, Żuławski’s film stars Jurassic Park’s Sam Neill as Mark, a Russian spy who returns home to find that his wife, Anna (Isabelle
Adjani), has left him and wants a divorce. When Anna refuses to divulge why, only saying that she has not left him for someone else, Mark grows suspicious and
has her tailed. What he eventually discovers is a horrifying secret beyond his comprehension, one which awakens a long-dormant wellspring of anxiety,
resentment, and despair between the two that threatens to tear apart not only their small family, but their very sanity as well.
</item 151>

<item 152>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
But Serge and the rest of his caustic family members have agendas too. Unpacking every lie and scheme in this movie takes every minute of its run time, and it’s
guaranteed that audience sympathies will shift half a dozen times in the process. As a crime story, it’s a gem; as a character story, it’s even better. —Tasha
Robinson

44. They Cloned Tyrone

Director: Juel Taylor

Cast: John Boyega, Teyonah Parris, Jamie Foxx

Where to watch: Netflix

Juel Taylor’s Blaxploitation-inspired romp follows a drug dealer, a pimp, and a prostitute who inadvertently stumble upon a clandestine government facility that
has been secretly experimenting on their neighborhood from the shadows. Faced with the horrifying reality of their situation, the trio band together to do the
only thing they can — find a way to spread the truth and fight back against their oppressors.
</item 152>

<item 153>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
For fans of martial arts cinema, Fist of the Condor is a must-watch. —PV

46. The Hunger Games: The Ballad of Songbirds & Snakes

Director: Francis Lawrence

Cast: Rachel Zegler, Tom Blyth, Peter Dinklage

Where to watch: Theaters

The Hunger Games series is one of the few where the movies are often just as good as the books. The new prequel movie, which focuses on a young President Snow
(played excellently by Tom Blyth), is no exception. With a particular attention to detail and some masterful songs to really color the world, The Ballad of
Songbirds & Snakes is a rare meaningful prequel that bolsters the existing narrative. —Petrana Radulovic

45.
</item 153>

<item 154>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Exorcism is a specific form of prayer that the [Catholic] Church uses against the power of the devil."

The Catholic Church distinguishes between two forms of exorcisms, said Reehil. Exorcisms are either "major" or "minor."

"A major exorcism is performed only for one, who is demonstrably possessed by a demon or demons, and may only be performed by a priest the bishop has
specifically permitted to do so," said Reehil.

Conversely, a minor exorcism is associated with sacraments and blessings, said Reehil.

"Demonologists distinguish three levels of demonic incursion," explained Reehil. These three levels are temptation, obsession (which is also called
"oppression") and possession.
</item 154>

<item 155>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Wan put his dream (nightmare?) on screen for us all to enjoy. —Matt Patches

The Mist

Director: Frank Darabont

Cast: Thomas Jane, Marcia Gay Harden, Laurie Holden

Where to watch: Digital rental/purchase

Any fan of Stephen King worth their salt knows that the so-called king of horror has a lot of movie adaptations of his work. Few films have managed to eclipse,
let alone successfully adapt, King’s capacity for horror storytelling, with the exception of (a) Stanley Kubrick’s The Shining and (b) Frank Darabont’s The
Mist.

Darabont’s third adaptation of a Stephen King story, the film stars Thomas Jane (The Expanse) as a Hollywood poster artist living in Maine who, along with his
wife and son and the rest of his neighbors, takes shelter in a supermarket in the wake of a mysterious storm that covers the town in a deadly mist.
</item 155>

<item 156>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
This movie is colorful, funny, scary, tense, and an incredibly fun time. If you like the Evil Dead movies, this is one you must check out; Sam Raimi basically
directly ripped one of Spooky Kind’s fight sequences for Evil Dead II. —Pete Volk

Alone

Director: John Hyams

Cast: Jules Willcox, Marc Menchaca, Anthony Heald

Where to watch: Hulu, Kanopy

A taut spine-chiller from John Hyams (Universal Soldier: Day of Reckoning), Alone is your classic woman-on-the-run thriller. Jessica (Jules Willcox), a recent
widow, is in the midst of moving. If that wasn’t enough stress, a creepy man (Marc Menchaca) appears to be following her on the road. After he slashes her
tires, she crashes and wakes up in his basement. What follows is a tightly crafted thriller with great performances, outstanding direction, and enough tension
to keep your heart pounding throughout the 98-minute running time.
</item 156>

<item 157>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—Joshua Rivera

Oct. 23: Eyes Without a Face

Where to watch: Criterion Channel, Max

The late 1950s weren’t exactly a booming era for French horror films. While Henri-Georges Clouzot’s psychological thriller Diabolique received an effusive
reception upon its release in 1955, the prevailing attitude of French critics at the time was that horror was antithetical to the high-minded standard of what
French cinema should aspire to. Eyes Without a Face bucked against this perception, taking what would otherwise be a standard mad scientist tale and turning it
into a dark horror fable about love, guilt, and madness.

The film follows Dr. Génessier, a renowned plastic surgeon wracked with guilt over a car accident that disfigured his beloved daughter Christiane’s face.
</item 157>

<item 158>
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
</item 158>

<item 159>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
There’s no comics-style backstory that demands pre-movie study.

Still, complete newcomers checking out the movie to see what the fuss is about may be confused for other reasons. The movie’s backstory is parceled out
awkwardly, in ways that are sometimes confusing. Characters’ decisions don’t always make sense. And there’s as much family melodrama as thrill-ride scares.
There isn’t much you can do about it except assure yourself that any confusion you experience in watching it isn’t just you. The movie is kind of weird, and not
because of some missing fan-only information that unlocks all its inconsistencies. The for-the-fans vibe Blum described applies more to whether the average
person will care about this story, not whether they can understand it.

Will Five Nights at Freddy’s experts enjoy the movie more?

Longtime fans hungering for an exploration or expansion of the game series’ continuing mythology should prepare themselves to see something more simplified.
</item 159>

<item 160>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Evans’ mesmerizing Apostle deliberately starts in roughly the same place as the classic 1973 suspense thriller The Wicker Man, with a lone man heading to a
remote Welsh island after getting a letter suggesting his sister is being held against her will there by a dangerous cult. Worming his way into the community by
pretending to be a convert, Thomas (Dan Stevens, even more feral and intense than he is in The Guest or Beauty and the Beast) inevitably discovers a lot of
nasty work going on on the island.

Evans charts his own course with Apostle, veering far from the Wicker Man mold and into much bloodier territory. But he takes advantage of some of the same
ideas: the ominous isolation of the island, the close-knit secrecy of its community, the predatory ideas that have flourished there under charismatic
leadership. Stevens is particularly terrific in this movie, lunging from one scene to the next like a humanoid wolf who can barely contain his bloodlust.
(Thomas has plenty of closely held secrets of his own.)
</item 160>

<item 161>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Sandman season 2

Netflix announced in November 2022 that its live-action series Sandman, based on Neil Gaiman’s seminal horror-fantasy comic, had been greenlit for a second
season. No date has been announced yet, and given the scale of the visual effects involved in the first season, it’s a fair bet that we won’t see the second
season until late 2024 or early 2025 at the earliest. Given that the first season covered the arcs of the first two Sandman graphic novels, Preludes and
Nocturnes and The Doll’s House (with side stories from the third volume, Dream Country), it’s a fair bet that season 2 will continue with book four, Season of
Mists, the heavily foreshadowed confrontation between Morpheus (Tom Sturridge) and Lucifer (Gwendoline Christie).
</item 161>

<item 162>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
And a total Five Nights novice might even prefer the sillier, shorter Cage version.
</item 162>

<item 163>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
That’s a bold, almost sadistic choice, but the sleek presentation, sharp script, and riveting performance by Sandra Hüller — perhaps the year’s best by any
actor — keep you on the hook. —OW

19. Knock at the Cabin

Director: M. Night Shyamalan

Cast: Dave Bautista, Jonathan Groff, Ben Aldridge, Rupert Grint

Where to watch: Prime Video, or for digital rental/purchase

This recent stretch of M. Night Shyamalan films has marked a fascinating chapter in the career of one of the most idiosyncratic directors working today. Coming
off of the success of 2021’s Old, Knock at the Cabin marks Shyamalan’s return to one of the most understated yet prevailing themes of his work: religious terror
and despair in the face of the unexplainable.
</item 163>

<item 164>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
The gang standing around among live-action backgrounds is creepy enough on its own, but hearing the beloved characters be accosted by unseen forces as they
sprint through the woods is downright scary — particularly if you were a kid watching this for the first time in 1999, well before you saw The Blair Witch
Project.

But the best part of The Scooby-Doo Project comes at the end when, much like the other Scooby-Doo movies of the time, we get a soft implication that the
supernatural elements of the story were actually real and the horrors won’t stop when the villain’s mask comes off. It’s a downright haunting ending, and
manages to match the excellence of its source material, which is high praise for any horror movie, let alone a Scooby-Doo parody. —AG

Oct. 10: Saloum

Where to watch: Shudder, AMC Plus

One of the best movies of 2022 was this criminally underseen Senegalese thriller. Saloum follows three extremely cool mercenaries whose post-mission flight home
gets interrupted.
</item 164>

<item 165>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
The film was adapted from John Ajvide Lindqvist’s 2004 novel of the same name, which inspired not just this Swedish film, but a 2010 American adaptation, a
comic-book prequel, and two stage plays. The latter has its own legacy — it was adapted by the magnificent National Theater of Scotland, and it eventually had a
run at St. Ann’s Warehouse in 2015. Few books inspire so much additional great art. So I suppose I’m recommending the book just as much as the film. —Chris
Plante

Malignant

Director: James Wan

Cast: Annabelle Wallis, Maddie Hasson, George Young

Where to watch: Max

There was just no way to see it coming. After the Conjuring and Insidious franchises, plus blockbuster turns with Furious 7 and Aquaman, James Wan could have
cashed in chips to make another moody franchise-starter to stretch his jump-scare muscles.
</item 165>

<item 166>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
—OW

20. Anatomy of a Fall

Director: Justine Triet

Cast: Sandra Hüller, Swann Arlaud, Milo Machado-Graner

Where to watch: Theaters

The premise could set up a tacky 1990s courtroom drama or erotic thriller: A woman’s husband falls from a balcony and dies while she was in the house. Did she
do it? Anatomy of a Fall is not one of those movies, but it’s not not one of those movies either. Justine Triet’s Palme d’Or-winning procedural is not a
thriller, but it is thrilling; and even though Triet stubbornly refuses to pick any of the obvious ways her film could resolve itself, it achieves a deep and
lingering payoff anyway. Anatomy of a Fall is a hypnotic well of a movie in which the truth of what happened only seems to recede the deeper you dive into it.
</item 166>

<item 167>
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
</item 167>

<item 168>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—TE

Oct. 24: Overlord

Where to watch: Paramount Plus, Pluto TV

This slept-on genre-mashing gem takes a cast of excellent actors about to do bigger things (Jovan Adepo, Wyatt Russell, John Magaro, Pilou Asbæk, and more), and
an up-and-coming director (The Pope’s Exorcist’s Julius Avery) and places them behind Nazi lines during World War II. The Nazis are up to more than usual this
time: There be zombies in these labs.

On the eve of D-Day, a group of Allied paratroopers are sent into Germany on a covert mission. Things go wrong instantly when their plane crashes, and they soon
discover twisted Nazi experiments after connecting with the residents. Things get bloody fast, with great action from second unit director Shaun O’Dell (The
Woman King, Brotherhood of the Wolf) and stunt coordinator Jo McLaren (Heart of Stone).

Overlord is a gleeful, intentionally ridiculous Nazi-zombie-bashing time, with tight direction and a fantastic group of actors.
</item 168>

<item 169>
Every movie and show coming to Netflix in November (Polygon, 2023-11-01T12:00:00+00:00)
This docuseries digs into questions that still swirl around the case.

Wingwomen (Netflix Film)

From Netflix: Tired of life on the run, a pro thief decides to retire — but not before one easy last job with her partner in crime and a feisty new getaway
driver.

13 Going on 30

13 Hours: The Secret Soldiers of Benghazi

60 Days In: Season 5

The Addams Family

The Big Lebowski

The Change-Up

Desperado

Downsizing

Drag Me to Hell

Love in the Wild: Season 1

Madea’s Family Reunion

The Mummy (2017)

Paul Blart: Mall Cop

Paul Blart: Mall Cop 2

Pitch Perfect

The Scorpion King

Scott Pilgrim vs. the World

Sherlock Gnomes

Six Feet Under: Seasons 1-5

Sixteen Candles

The Social Network

Ted 2

Victorious: Season 3

Whiplash

Available Nov.
</item 169>

<item 170>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
—PV

From our list of the best horror movies on Netflix:

Levan Gabriadze’s Unfriended pulls the audiences through the screen — almost literally. Viewed entirely from the perspective of a computer desktop, 2014
supernatural horror film centers around a Skype call between a group of high school students who are joined by an unknown presence known only as “billie227.”
What at first appears to be a prank swiftly morphs into something much more horrific, as the mysterious stranger begins to reveal terrifying secrets about each
of the friends before killing them off one by one. Unfriended is thoroughly gripping extrapolation of our always-online world, a world where vengeful
poltergeists and doxxing exist side by side and no secret or offense goes undiscovered or unpunished.
</item 170>

<item 171>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Kuroneko centers on the story of two women, a mother and her daughter-in-law, who are raped and murdered by a wandering band of samurai who set fire to their
family home. Haunted by vengeance, their spirits forge a pact with the demons of the underworld, resurrecting them in exchange for the death of any samurai
unfortunate enough to cross their paths. As the death toll rises, a young samurai is enlisted to fend off the wayward spirits once and for all, unaware of
either the origins behind their malice or their tragic connection to his own past.

Kiyomi Kuroda’s cinematography in Kuroneko is a master class in minimalism, employing an intense contrast of light and shadow to produce sequences that feel
downright otherworldly to behold.
</item 171>

<item 172>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
2023

Aquaman and The Lost Kingdom: Dec. 20

Expect online fandom debates to go ballistic again as we get closer to the sequel to James Wan’s joyously goofy 2018 under-the-sea extravaganza, Aquaman. Jason
Momoa is back as the titular superhero/sea king, with Nicole Kidman returning as his mother, Atlanna. Ben Affleck is reprising his role as Bruce Wayne/Batman,
Patrick Wilson is back as undersea usurper Orm the Ocean Master, Yahya Abdul-Mateen II is back as the villain Black Manta, and Wan is back at the helm. But most
of the early noise about Aquaman and the Lost Kingdom has been about the return of Amber Heard as Aquaman’s love interest, Mera — after the long, contentious
legal battle between Heard and Johnny Depp, expect the lead-up conversation about this one to be noisy.

2024

Joker: Folie à Deux: Oct.
</item 172>

<item 173>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Produced after Kurosawa’s Cure (which we featured on last year’s Halloween calendar), Pulse is widely celebrated as one of the foundational texts in the canon
of J-horror cinema, alongside Hideo Nakata’s Ring and Takashi Shimizu’s Ju-on: The Curse. Eerie and methodical, Kurosawa’s film is a nihilistic meditation on
technology and human relationships that presages an advent of loneliness in a world growing more and more “connected” with each passing day. Rife with imagery
that will stay with you long after it’s over, Pulse is a tremendous and terrifying movie worth experiencing. —TE

Oct. 5: Apostle

Where to watch: Netflix

Don’t confuse Gareth Edwards (director of The Creator and Rogue One: A Star Wars Story) with Gareth Evans, director of the Raid movies. If you do, you may sit
down to the Netflix-exclusive Apostle expecting expansive, detail-driven science fiction, and be unpleasantly surprised when you get a grimy, extremely gory
period piece that goes to startling extremes.
</item 173>

<item 174>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

Whether it’s something gory and macabre, silly and irreverent, or eerie and unsettling, the genre of horror is as rich and varied as the multitude of ghosts,
ghoulies, and homicidal maniacs that go bump in the night.

Looking for the best horror films available to stream on Netflix, Hulu, Max, and Paramount Plus? No worries, we’ve got the goods. We’ve combed through the
libraries of each of the major streaming platforms to bring you a list of our most recommended horror movies. Here are the best horror movies you can stream
right now, from old classics to new hits. Our latest update added Encounters of the Spooky Kind.
</item 174>

<item 175>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Whether it’s the upside-down kiss, the death of Uncle Ben or Jefferson Davis, or simply the spider bite that starts it all, Spider-Man 2099 believes that
upholding these canon events, even the painful ones, is key to preserving the stability of each strand of reality. Miles disagrees, believing it is Spider-Man’s
job to resist the seemingly inevitable — to always do what’s right, not simply what’s preordained. The film ends with a promise of pushing back against
Spider-Man 2099, and with it, the established canon.

I was hungry for Spider-Man 2 to push back in a similar way — to treat the established story like Angela Carter repurposing “Little Red Riding Hood” to her
whims, like Michael Cunningham plumbing “Rumpelstiltskin” for a story about the desire to have a child, or like Helen Oyeyemi and her body of work.
</item 175>

<item 176>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
And for the score: Thom Yorke. Yes, Radiohead Thom Yorke.

Where other directors would have obsessively recreated a source text, rebooting it into something unrecognizable, Guadagnino’s film is an homage — the sort of
movie you imagine Argento would make with the budgets and creative freedom afforded by tech companies trying to buy cultural capital. It’s more political. More
grotesque. The ending is just more.

The truth is 2018’s Suspiria and the original Suspiria should be enjoyed together. In the past, that’s been a challenge, with the original film being
surprisingly difficult to watch — especially if you prefer streaming. But this month, Criterion Collection has you covered, allowing for one of the most batshit
double features of your life. —CP

Oct.
</item 176>

<item 177>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Bouncing from the early days of a daydreaming scientist to the congressional hearings of his eventual political confidant to Oppy’s eventual time at Los Alamos,
his $2 billion built-from-the-ground-up research base, Nolan litters the drama with factual detail ripped straight from the book. Yet at every turn, he ditches
the Bohemian Rhapsody school of explanation to handwave away complicated mathematical explanation and legalese that might tie a complicated situation up in
knots. Like in everything from The Dark Knight to Dunkirk, stakes do the talking — Oppenheimer must end the war. Throughout time he wrestles with turbulent
family life, the burial scrutiny of a blacklist-giddy government that wants names of his Communist pals, and the heartbreaking fact that the Jewish people, his
people, are under attack… but it all comes back to the bomb. There’s a ticking clock, and yet again, Nolan takes full advantage.
</item 177>

<item 178>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Killers of the Flower Moon is an act of lamentation. A cinematic wail against one of the many foundational horrors of these United States, a crime that is still
in living memory, its ill-gotten gains still propping up any claim to prosperity the nation has today.

With tremendous conviction, director Martin Scorsese’s reverent, methodical film adapts David Grann’s 2017 account of the reign of terror that plagued the Osage
in the 1920s, paring back the sprawling story to focus on Burkhart (Leonardo DiCaprio), Hale (Robert De Niro) and Mollie Kyle (Lily Gladstone), the Osage woman
who would marry Burkhart and pay for it with the lives of her entire family.

Through the Burkhart marriage, Scorsese renders the crimes committed against the Osage in miniature, three and a half hours of rumination on the theft and
bloodshed that watered the prosperity of white America, endured in stifled silence for a century.
</item 178>

<item 179>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Nobody ever accused Sofia Coppola of lacking taste. Adapted from Priscilla’s memoir about life with Elvis — who groomed her to be his companion from the age of
14 — Priscilla is a dreamy, uneasy, claustrophobic study of life in a gilded cage (a Coppola specialty). Cailee Spaeny and Jacob Elordi are stunning in the lead
roles, and Coppola, empathetic as ever, is careful neither to let Elvis off the hook nor damn this damaged man completely. It’s a fascinating companion piece
for Baz Luhrmann’s Elvis, a brassier study of the man as performer that only skirts his domestic life, but shows he had a cage of his own to contend with. —OW

20.
</item 179>

<item 180>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
Killers is a classic Scorsese Catholic reckoning. This time, the director is concerned with white supremacy and systemic racism, full of unsparing and punishing
conclusions and self recriminations in the wake of George Floyd’s death and the 2020 protests. (In a press conference on Oct. 16, Scorsese described the film as
“a story of complicity, a story of sin by omission.”)

Scorsese is expressing guilt and culpability as a beneficiary of this inequality. In the movie’s closing minutes, he literally puts himself squarely in the
frame. That’s a level of awareness that goes beyond the introverted morality plays he grappled with earlier in his career: It’s a mature framing of the
individual, and the responsibilities we have toward one another, on a societal scale.

In a charitable light, adding himself to the movie as the voice of its final reckoning is a bold statement of accountability.
</item 180>

<item 181>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
Advertisement

That idea gives the film its raucous opening, what might be the most horribly enjoyable 13 minutes of a film all year – a sick and clever movement that launches
the film’s action amid the craze of a Black Friday sale. In the great tradition of seasonal horror classics, the move lets Roth critique the gross
commercialisation of the holiday, tap into our era’s increasingly stoked class divisions, and evoke the horror genre’s rich legacy: the hordes of rampaging
shoppers rushing the shopping mall feel like a direct nod to George Romero’s classic anti-capitalist screed, Dawn of the Dead (1978). Gina Gershon and Patrick
Dempsey in Thanksgiving. “I love Dawn of the Dead, zombies running the mall, and very much in line with Romero’s views on consumerism run amok. That’s what it’s
all about. There’s a real darkness underneath it and it’s not just people’s greed that’s behind [the frenzy of these] Black Friday sales,” says Roth.
</item 181>

<item 182>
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
</item 182>

<item 183>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
In this film, a group of survivors hide out in an abandoned house in western Pennsylvania at the start of a zombie apocalypse. Led by the level-headed Ben
(Duane Jones), the group not only has to deal with the conflict of zombies trying to break in, but internal conflicts stemming from disagreements on how to
handle their precarious predicament.

Night of the Living Dead is the first example of Romero’s typical blend of jaw-dropping (and stomach-churning) practical effects and astute social commentary.
Fun fact: This movie came out a month before the MPAA film rating system, which meant a heaping amount of controversy when children were able to see the quite
graphic movie in theaters. And another fun fact: Night of the Living Dead was never copyrighted and is in the public domain because of an error by the original
theatrical distributor.
</item 183>

<item 184>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
The Killer is the kind of movie that can throw in a fight scene for five minutes that’s better than almost any fight in a mainstream movie this year, then never
go back to hand-to-hand combat again. In other words, it’s a David Fincher movie through and through.

Fincher is famous for his precision on set and his dedication for finely honing every aspect of his films until they’re exactly what he needs. And yet, his
movies never feel stodgy, tight, or lifeless; he makes it look easy. And that’s where The Killer truly excels. It breezes by every assassin movie and thriller
trope, executing each one flawlessly, all while making a snide comment about it. It’s the kind of movie that feels so effortless and smooth that it makes you
wonder why all movies can’t be this good. But that’s Fincher’s gift; his films have the kind of quality and handmade perfection so precise it can be mistaken
for the work of factory machines… until you look a little closer. —AG

16.
</item 184>

<item 185>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
It’s an absolute miracle Scorsese and Schoonmaker manage to produce a masterpiece out of the chaotic pieces of this production process (again in post, with
ample voice-over). Everyone is letting loose, and to hear the actors and the director describe the shoot after the fact, it takes on something of a religious
quality, with Scorsese as the wrinkled shaman handing out the peyote.

What grounds it is the framing. Scorsese is telling us a familiar story we’ve come to expect from him, about criminals and the pleasure they take in committing
crimes and reaping the benefits. The brilliance is the way he mines filmgoers’ long relationship with his work, repurposing the style and tone of his gangster
classics and inserting it into the world of finance. As he’s done effectively since Casino, Scorsese weaponizes postmodernism, using viewers’ presumed existing
familiarity with his films as context.
</item 185>

<item 186>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Like many folk tales before they’re sterilized by pop culture, Pan’s Labyrinth is a fairy tale full of menace, danger, and horror — but also hope. It is both a
refuge from a turbulent time and an attempt to understand it, a parable that becomes timeless in its specificity with new meaning to discover every time it’s
revisited. Widely considered to be writer-director Guillermo del Toro’s magnum opus, it shows the director operating at the peak of his powers, with lavish
production design, evocative colors, and naturalistic performances juxtaposed with quiet, dangerous magic.

But what makes it a great film is astonishingly simple. Some movies endeavor to make sure you understand them. The best ones help you understand yourself. Pan’s
Labyrinth, in the end, wants to know what kind of person you are by the time the credits roll. —Joshua Rivera

Oct.
</item 186>

<item 187>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
Your time is precious, and your options are endless. The good news: We watch it all so you don’t have to. Polygon’s What to Watch highlights the best, the
funniest, the scariest, and the most exciting in movies, TV, and everything in between. Stop scrolling, start watching!

The streaming landscape is vast and hard to keep track of. TV shows pop up (and get canceled) seemingly overnight, and even if you’re in a place where you’re
looking for a new show to sink hours into, it can be overwhelming to make the right choice.

That’s what we’re here for. We’re going to keep this post updated with the most recent series on each of the major streaming platforms that we liked, as well as
some other options if our pick doesn’t sound like your particular jam.

So, below, find the best new shows on Netflix, Hulu, Prime Video, Max, Disney Plus, Paramount Plus, Apple TV, and Peacock.
</item 187>

<item 188>
Watch great noir this Noirvember (Polygon, 2023-11-15T16:00:00+00:00)
Irving Lerner directs the movie masterfully on a minimal budget: It’s a tight 81 minutes, aided by Edwards’ fantastic performance in the leading role and a
great all-guitar score from Perry Botkin. Catch up with a movie that inspired some of the greats, and learn more about film history in the process — all while
having a great time. —PV

More in this category: Force of Evil, Nocturne (1946), Female Jungle, Killer’s Kiss, Abandoned (1949), No Man of Her Own, Nightmare Alley (1947)

The neo-noirs

Search for “best neo-noirs” online, and you’ll get a thousand movies with dubious-at-best noir connections — practically all it takes to get a movie labeled as
neo-noir is a voice-over, a procedural plot with a lot of night shots, or a downbeat ending. But there are plenty of movies that update the genre squarely and
fairly, with an eye toward all the core conventions and the flavor that made noir such a memorable genre in the first place.
</item 188>

<item 189>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Oppenheimer has a magnitude worthy of the Trinity tests, but most admirable is that it never fetishizes the accomplishment of the bomb. The end will leave a
person absolutely furious, as it must. —MP
</item 189>

<item 190>
The best horror movies you can watch right now (Polygon, 2023-09-28T15:26:41+00:00)
— Austen Goslin

Climax

Director: Gaspar Noé

Cast: Sofia Boutella, Romain Guillermic, Souheila Yacoub

Where to watch: Showtime

Climax isn’t for the faint-of-heart — and we’re saying that in the context of a horror movies list. The movie is set at an all-night dance party inside a
gymnasium, which turns sour after someone spikes the sangria with a little too much LSD. Climax is told in beautifully disorienting long takes that go from
dozens of minutes of uninterrupted and propulsive dance sequences to hazy walks through hallways as the camera mimics the dizzy stumbling of the movie’s
characters. As the psychedelics kick in, so too do some of the attendees’ long-held feuds, leading to disastrous and horrifying consequences. It’s rare that a
movie truly defies description, but if you’ve got a strong stomach and a will to see something you haven’t before, Climax is the perfect movie for you.
</item 190>

<item 191>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
To operate the board, a person places their hands on a "planchette," which spirits purportedly move to spell out answers to questions.

In 1890, a Baltimore spiritualist and medium named Helen Peters asked the talking board what she should call it, said the website for the Talking Board
Historical Society. The board responded "O-U-I-J-A," which it said meant "good luck."

The Ouija board was patented the following year.

Legend regarding the Ouija board's patent says that Peters accompanied attorney Elijah Bond to the patent office, where the two were instructed by the patent
officer to prove that the board worked by spelling out his name, said Smithsonian Magazine.

THE EXORCIST, CHUCKY AND NEW HORRIFIC HAUNTS HIT UNIVERSAL STUDIOS ORLANDO'S HALLOWEEN HORROR NIGHTS

Peters reportedly asked spirits for assistance, and then spelled out the patent officer's name.
</item 191>

<item 192>
Martin Scorsese’s late-stage career has proved Quentin Tarantino wrong (Polygon, 2023-10-26T14:02:00+00:00)
Instead, it’s a fertile, vital body of work, virtuosic in entirely new ways, and as important in contextualizing his greatness as all the incredible work that
preceded it.

Old classics

Some of those nine movies are long-gestating bucket-list triumphs revisiting the pet subjects that defined Scorsese’s oeuvre in the 20th century, often directly
commenting on work from the front half of his career. 2002’s Gangs of New York, about how organized crime was woven into the operation of Scorsese’s native city
from its inception, is a prequel (or ancestor) to his classics Goodfellas and Casino. 2019’s The Irishman, about a man aging and dying with his guilt and sins
unresolved at the end of a life of crime, is intended as a bookend to his crime trilogy with Robert De Niro and Joe Pesci.
</item 192>

<item 193>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
—AG

Oct. 16: Project Wolf Hunting

Where to watch: Hi-Yah!; available to rent on Amazon, Apple, and Vudu

Sometimes, what you’re looking for is just literal tons of blood and gore. And when that’s contained in a premise that’s essentially “Con Air meets Predator,
with a bit of The Last Voyage of the Demeter,” that’s hard to beat.

Project Wolf Hunting is a Korean monster mash built out of an extremely fun idea. “What if a bunch of dangerous criminals rebelled on the cargo ship they were
being transported on, only to discover the ship is also transporting a monster?”

The story is necessarily light, and the characters are thinly drawn (although the effective costuming and makeup work go a long way), but that’s not what you’re
here for if you’re watching Project Wolf Hunting. You’re here for gory violence, and boy, is there a lot of it.
</item 193>

<item 194>
'Angels, demons, spirits and souls do exist,' says exorcist priest who warns against Ouija board use (FOX News - Lifestyle, 2023-10-30T09:45:20+00:00)
Divination and other occult practices are condemned by the Bible numerous times, Reehil noted.

"The very action of using [the Ouija board] has profound spiritual consequences [that are] beyond our control," he said.

CLICK HERE TO SIGN UP FOR OUR LIFESTYLE NEWSLETTER

Perhaps the most famous instance of purported demonic possession connected to Ouija board usage was the case of "Roland Doe," a young teenage boy from Maryland,
who underwent numerous major exorcisms in 1949, said Reehil.

Doe's story was adapted into the 1971 book "The Exorcist" by William Peter Blatty, which was then made into the 1973 movie starring Ellen Burstyn and Linda
Blair.

Reehil told Fox News Digital that he has personally seen six cases of demonic oppression that stemmed from Ouija board usage.
</item 194>

<item 195>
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
</item 195>

<item 196>
The Halloween Countdown: 31 days of horror to watch (Polygon, 2023-10-10T15:27:53+00:00)
Cat People is not only a key part of horror movie history, it’s a delightfully dark and sexy time positively radiating with atmosphere. The movie follows a
woman (Simone Simon) who is caught between her desire for a new man in her life (Kent Smith) and her belief that she is cursed to turn into a panther if she
becomes aroused. And at 73 minutes, it’s one of the shorter horror classics you can watch this fall.

Now for that jump scare origin. There’s a tense sequence in this movie where one character stalks another. Director Jacques Tourneur lets the tension build to
an unbearable level before surprising the audience with the sudden appearance of a bus. Often considered the first example of the modern jump scare, it was
called the “Lewton Bus” after producer Val Lewton, who used the technique again in later movies. —PV

Oct.
</item 196>

<item 197>
This horror flick boasts the best opening 13 minutes of a film you’ll see this year (The Age, 2023-11-15T18:30:00+00:00)
Save Log in , register or subscribe to save articles for later. Save articles for later Add articles to your saved list and come back to them any time. Got it
Normal text size Larger text size Very large text size It was 16 years ago that horror filmmaker Eli Roth first introduced the world to his slasher vision
Thanksgiving (tagline: “There will be no leftovers”), inspired by the seasonal horror films of his ’70s and ’80s youth such as Halloween (1978), My Bloody
Valentine (1981) and Silent Night, Deadly Night (1984). That was as a spoof movie trailer in the middle of Grindhouse, Quentin Tarantino and Robert Rodriguez’s
pulpy 2007 double-feature, where an axe-wielding pilgrim wreaked havoc on lusty teenagers around the backwoods of Plymouth, Massachusetts.
</item 197>

<item 198>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
2025

Superman: Legacy: July 11

The first of the new Gunn/Safran projects to actually get a release date, Superman: Legacy seems expressly designed to break the DCEU mold. Henry Cavill is
moving on from the Superman role, and Gunn, who plans to script the film himself, made several pointed references to this film being a break from past visions
of Superman: He called the film “the true foundation of [their] creative vision for the DC Universe,” and said he “can’t wait to introduce [their] version of
Superman.” The advance description for this one currently just says it’ll feature the character “balancing his Kryptonian heritage with his human upbringing.”

The Batman Part II: Oct. 3

The long, contentious history behind 2022’s The Batman didn’t leave much room for hope: As one of those movies that got bounced from team to team for years,
changing shape at every bounce, it looked like a project that was destined to be driven more by market calculation than by a specific vision.
</item 198>

<item 199>
The best new TV series on every streaming service (Polygon, 2023-10-25T16:09:11+00:00)
Castlevania: Nocturne picks up three centuries after the original, and while Trevor and Sypha may be dead, their legacy lives on in the series’ new protagonist,
Richter Belmont. Set amid the French Revolution, Nocturne follows Richter as he is enlisted by a young sorceress named Annette to fight against a conspiracy of
aristocrats who have allied themselves with a powerful enemy known as the Vampire Messiah. Haunted by the death of his mother at the hands of a mysterious
vampire named Olrox, Richter must call upon every ounce of his courage to face this new darkness and assume his birthright as a Belmont. Castlevania: Nocturne
is a terrific installment in the franchise that meets and exceeds the original Castlevania at its best. From its brilliantly realized character designs and
exhilarating action sequences to its beautiful score and nuanced take on real-life revolutions, the series is both an excellent continuation and fantastic entry
point for new audiences.
</item 199>

<item 200>
5 things to know before watching the Five Nights at Freddy’s movie (Polygon, 2023-10-26T21:11:01+00:00)
Typical enough for an adaptation, some of the more complicated lore has been stripped out, though it could probably be reintroduced in any sequel. This does
make the movie more accessible for franchise newcomers, whether Blum wanted that or not.

Also, fans might expect more screen time than they actually get for the core animatronics team of Freddy, Bonnie, Chica, Foxy, and Carl the Cupcake.

Is Five Nights at Freddy’s safe for kids?

For an ostensible horror franchise — one based on nostalgia for and subversion of animatronic characters that date to the 1980s — the Five Nights at Freddy’s
games have a surprising amount of young fans. Its kid appeal is an echo of a time when playgrounds were alight with elementary school kids describing the antics
of Freddy and/or Jason, whether witnessed firsthand or pieced together from rumors.
</item 200>
=== END ITEM id=7f7924af7a4168df ===
