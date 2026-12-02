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

=== ITEM id=557f2fd24f084e4e ===
Gold sentences and facts:
Sentence 0: The highly anticipated follow-up to 2018’s Spider-Man: Into the Spider-Verse sees Miles Morales facing off not only against a dimension-hopping nemesis in the form of the Spot, but a whole multiverse of Spider-Mans, Spider-People, and even a Spider-Dinosaur as he attempts to save the day once again.
  Fact 0.0: The follow-up to 2018's Spider-Man: Into the Spider-Verse is highly anticipated
  Fact 0.1: The follow-up sees Miles Morales facing off against a dimension-hopping nemesis in the form of the Spot
  Fact 0.2: The follow-up sees Miles Morales facing off against a whole multiverse of Spider-Mans, Spider-People, and even a Spider-Dinosaur
  Fact 0.3: Miles Morales is attempting to save the day once again
Sentence 1: Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
  Fact 1.0: Mainstream Spider-Man stories are increasingly Spider-Men stories
  Fact 1.1: Spider-Man 2 is the third Spidey game from Insomniac
  Fact 1.2: Spider-Man 2 is no different from mainstream Spider-Man stories

Retrieved items:
<item 1>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
And if you just enjoy a good yarn and have access to basically any screen and $15, then you’re a perfect mark too. It runs as well on console and PC as it does
on iOS and Android, so don’t fret about where you play, just do so and soon! Before Square Enix stops investing in all these oddities. —Chris Plante

22. Marvel’s Midnight Suns

Developer: Firaxis Games

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

[Ed. note: Marvel’s Midnight Suns was released in 2022, but it just barely missed the cutoff for our best video games of 2022 list, so it’s eligible for our
2023 awards.]

I know what you’re thinking: Another licensed Marvel game? Come on, right? But hear me out. I played Marvel’s Avengers, too, and this isn’t that.
</item 1>

<item 2>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
As we donned Samus’ suit and explored strange planets, aggressive alien lifeforms could now get right in our faces, forcing us to dodge, strafe, and roll (in
morph ball form, naturally) using all three dimensions. No longer would we sit back and watch as Samus dipped her toe into a pool of lava; in first-person, as
molten fire spread over our visor, we’d really feel the pressure to find that Varia Suit upgrade. And perhaps most importantly, from behind Samus’ visor, we
gained the ability to scan our enemies and environment, collecting and translating logs from the long-dead Chozo aliens who once inhabited these now-hostile
places.

The world of Prime is harsh and unrelenting. (Save points will, at times, be quite far from one another.) But it’s worth buckling down and pushing through the
pain points to discover this world’s secrets. —M. Myers

18.
</item 2>

<item 3>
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
</item 3>

<item 4>
Polygon’s 2023 roundup celebrates diverse films: *Barbie*’s irreverent, affectionate satire and Gosling’s “I’m Just Ken”; *Across the Spider-Verse*’s inventive
animation, emotional depth, and cliffhanger; and *The Boy and the Heron*’s tactile fantasy of grief. *Suzume* links disaster with healing, while *Asteroid City*
probes art and connection. Other picks include *Showing Up* on vulnerable
</item 4>

<item 5>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Sure, everyone in that room is trying to hold things together. Mary Jane wants to impress Norman, Harry wants to impress Norman and Mary Jane, Peter loves Mary
Jane but doesn’t dare hurt Harry, and Aunt May is finishing what’s presumably a dope turkey, in an attempt to care for all of them.

It’s the trying that counts: Life can be hard, weird, and cruel, but while sitting down for a meal with our nearest and dearest, maybe for at least a little
while, we won’t need to have it all figured out.

Not all Spider-Man Thanksgiving dinners end up falling apart, and some succeed in reminding Peter that he isn’t alone. The first season of The Spectacular
Spider-Man ends with a bang: One of Peter’s closest pals, Eddie Brock, has become Venom, and has threatened everyone Peter holds dear. This comes just after
Peter himself was infected by the symbiote, and went through the now-iconic throes of pushing everyone away.
</item 5>

<item 6>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
One can even call her the third unofficial superhero in the latest PS5 exclusive.

A refreshing take on Mary Jane’s stealth missions makes her a strong character in Marvel’s Spider-Man 2

ADVERTISEMENT Article continues below this ad

In the first title, stepping into MJ’s shoes was a great concept, but the devs somehow couldn’t execute the plan flawlessly. As a result, missions featuring her
as a playable character were heavily criticized by most of the fans. There was nothing too special about those quests whatsoever.

Now, looking at Mary Jane in Marvel’s Spider-Man 2, there’s a very clear difference one can make out. In short, it feels comparing night and day. Being a
journalist at The Daily Bugle, her character is bound to go places in order to investigate mysteries. The first game had such situations, but the sequel
improved on them. It gives MJ a lot more strength instead of being someone who always needs to be rescued in the last moment. But how?
</item 6>

<item 7>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feelings of loneliness spike during the holidays, meaning that there’s a good chance you’ll feel even more like Peter Parker when late November rolls
around.

It’s what makes the Thanksgiving scene in the 2002 Spider-Man film so engaging. That whole movie is an exercise in heart-on-your-sleeve sweetness. Everyone
who’s seen it knows the Thanksgiving dinner rapidly descends into chaos, with Norman Osborn ominously sticking his fingers into Aunt May’s sweet-potato
casserole, figuring out Spider-Man’s secret identity, and delivering a grossly sexist diatribe to his son Harry, leaving Harry and Mary Jane at odds with each
other. Aunt May and Peter clearly wind up with a ton of leftovers after everyone else storms out.

But for Peter, who’s just lost his Uncle Ben and has been facing the initial trials of being Spider-Man, there’s a nice moment of personal respite at the
opening of that scene, where he walks into a room where he knows he’s loved, bearing an offering of cranberry sauce,.
</item 7>

<item 8>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
But how?

Compared to the lack of interactivity in 2018’s Spider-Man, MJ is now capable of tackling the enemies around her. In the first title, all she could do was to
move from one point to the other. Now, she’s able to do more than that – make pretty good and lethal moves. To be precise, the devs have given MJ a little
firepower, if not in too much capacity. Now, she’s got weapons instead of being clueless in moments of being vulnerable against armed enemies. Yes, she hasn’t
got any superpowers, but she’s got other means to help herself out.

Due to such involvement, players have now got a reason to be more invested into a given mission focusing on MJ. It wasn’t the case at all taking into
consideration her previous iteration in Insomniac’s original game. Mary Jane can now handle the circumstances in her own manner, thus breaking free from the
linear approach of just trying to hide and escape.
</item 8>

<item 9>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Marvel built its comic book revolution on the back of one idea: rendering colorful superheroes as relatable. In the mid 20th century, DC do-gooders were
essentially square-jawed Sunday school teachers, which let Marvel corner the market on heroes with human depth and fragility. The Fantastic Four were vulnerable
to insecurity and in-fighting. The X-Men represented the cost of bigotry on a wide scale.

But Spider-Man represented this new wave best. Consumed by youthful everyman angst and desperate to find balance in his life, Spider-Man is broadly sympathetic.
We identify with his struggles and his little glimmers of connection and triumph — which makes him the perfect superhero for Thanksgiving. And Spider-Man
writers know it.

Thanksgiving has a complicated history, tied to the roots of American colonialism, and more recently processed through a lens of joyful capitalism. But feeding
friends and family is perhaps one of the most humane acts we can pursue.
</item 9>

<item 10>
Polygon’s 2023 roundup celebrates horror, remakes, sci-fi, and inventive gameplay. Highlights include *Amnesia: The Bunker*’s tense survival, *System Shock*’s
faithful modernization, *Jedi: Survivor*’s heartfelt adventure, and *Starfield*’s expansive possibilities. *Metroid Prime Remastered*, *Cyberpunk 2077: Phantom
Liberty*, *Dead Space*, *Octopath Traveler 2*, and *Resident Evil
</item 10>

<item 11>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Or, to give a more mass media example, like Star Wars: Visions, which gives creative leeway to a variety of animators and storytellers to play with the very
basics of what makes Star Wars Star Wars.

Spider-Man 2 doesn’t go quite this far, but where it does go is still satisfyingly slant. Wrinkles to critical characters and plot points will keep even
seasoned Spider-fans on their toes. Moreover, it plays like a dream, with smart additions to combat that enhance the power fantasy of being Spider-Man. Each
Spider-Man now has a full arsenal of special moves and gadgets that complement one another, making even the most basic combat encounter feel like a
choreographed ballet of kicks, thwips, and zaps. The game is beautifully rendered, taking full advantage of the newest PlayStation, with such detailed textures
on each unlockable suit that you’d swear they were real, and ray-traced window after ray-traced window in a loving rendition of New York.
</item 11>

<item 12>
Polygon’s 2023 picks celebrate inventive play and storytelling. **Tears of the Kingdom** tops the list, praised for Ultrahand construction, exploration, and a
richly reimagined Hyrule. **Baldur’s Gate 3** makes player choices and dice-driven stories feel personal; **Alan Wake 2** turns fractured narratives into
dreamlike mystery. **Super Mario Bros. Wonder** refreshes 2D platforming, while **Pikmin 4** charms with
</item 12>

<item 13>
Polygon praises *Barbie* as a rapid-fire, joke-packed comedy that mixes big life messages with irreverence while honoring the complicated feelings Barbie
inspires. Ranked eighth, *Spider-Man: Across the Spider-Verse* builds on its predecessor’s influence with bolder visuals, more characters, and deeper emotional
threads. Its multiverse worlds each use distinctive animation: Spider-Gwen’s watercolor imagery shifts with her story, while Spider-Punk’s collage aesthetic
reinforces his rebelliousness. The film is
</item 13>

<item 14>
Polygon’s coverage spans celebrity culture, nostalgia, and standout 2023 games. It examines *The Crown*’s mix of fact and fiction, Britney Spears’s
conservatorship and struggles, Taylor Swift’s record-breaking year and reclaiming her music, and the Sphere. Game highlights include inventive, genre-defying
titles such as *Hi-Fi Rush*, *Dredge*, *Venba*, *Chants of Sennaar*, *Tears of the Kingdom*, and *Bald
</item 14>

<item 15>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up. Their two stories are threaded together, allowing for randomized
encounters where Peter might show up while you’re playing as Miles (or vice versa), with the two of you tag-teaming a random criminal and slamming them into the
ground in what feels like the world’s least fair fight. And yes, they do the Spider-Man-pointing-at-Spider-Man meme in-game. And yes, it is charming the first
time (though maybe less so the second). The main story sometimes swaps Spider-Mans mid-mission, as in the dramatic opening sequence where Sandman coats the city
in dust as Peter and Miles rush to help firefighters and first responders, with eerie echoes of 9/11. Side missions often allow either Spider-Man to tackle
them, but the main story beats require one or the other, as each hero is allowed his full particularity as a singular Spider-Man.
</item 15>

<item 16>
Polygon’s 2023 games roundup praises Fire Emblem Engage as an excellent, player-driven tactics game whose weak, trope-heavy story is easy to skip. Pizza Tower
(#38) is called a perfectly realized game. Octopath Traveler 2 improves on its predecessor with varied character stories and inventive structure. Dave the Diver
(#12) combines fishing with restaurant management.
</item 16>

<item 17>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
You can even wear them as mourning jewelry.

This Pathfinder 2nd edition-compatible setting has been as enchantingly addictive as the fictional ichor that propelled Ourichor into the renaissance era that
the project is named after. While there are only two exquisitely illustrated supplements on creatures and equipment available currently, I recommend those with
a love of the unusual to keep an eye out for more in the years to come, such as the upcoming Paragons of Luminant Age that introduces NPCs and explores their
motives through the four moons.

Marvel Multiverse Role-playing Game

As a role-player, I’ve spent a lot of time looking for a good lightweight superhero RPG. I’ve tried quite a few but had yet to find one that really hit the mark
for me until I tried Marvel Multiverse Role-playing Game. I have to say, I was initially dubious about this game but it has blown me out of the water.
</item 17>

<item 18>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Mike Mahardy

How the Polygon top 50 list works

Over the past few weeks, the Polygon staff voted, championed, debated, and ultimately threw up its hands and marveled at the list of mammoths, curiosities,
puzzle boxes, and black holes that is our top 50 games of 2023. Any video games that were released in 2023, received substantial updates in 2023, or achieved
renewed cultural relevance in 2023 were eligible for this list. Last year, the cutoff for consideration was Nov. 30. (You’ll notice a certain Firaxis Games
joint fairly high up our list.) This year, the cutoff was the same. Should we be thoroughly enamored with Warhammer 40,000: Rogue Trader or Avatar: Frontiers of
Pandora, we’ll make sure they’re considered for next year’s top 50.

Top 50

50. Mr. Sun’s Hatbox

Developer: Kenny Sun

Where to play: Nintendo Switch and Windows PC

Mr.
</item 18>

<item 19>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Beleaguered movie theaters got a boost this year from film fans who made an event out of seeing two radically different movies back-to-back: a slyly satirical
movie about a living fashion toy, and a heavy, grim historical drama about the father of the atomic bomb. While Barbie and Oppenheimer do have a clear theme in
common, they’re still radically different movies. But the way they collectively dominated the 2023 box office and the cultural discussion is a strong reminder
that regardless of tone or topic, a great story, told passionately, stands out. Cinephiles can be drawn to just about any movie in any genre, if it’s well
crafted and engaging, no matter what kind of fruit it is.

Here at Polygon, we have pretty eclectic collective tastes: Some of us are hungriest for action, horror, epic fantasy, or challenging science fiction, while
some of us prefer complicated drama or dark neo-noir, and others are drawn to musicals, comedy, animated adventures, and other lighter fare.

Our best-of-the-year list reflects that range.
</item 19>

<item 20>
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
</item 20>

<item 21>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Happy Friday, Polygon readers! Each week, we round up the most notable releases to streaming and video rental, highlighting the biggest and best new movies for
you to watch at home.

This week’s biggest debut is Spider-Man: Across the Spider-Verse, which is now streaming on Netflix. That’s not all, as Insidious: The Red Door — the fifth
installment in the Insidious horror franchise — also arrives on the platform this week alongside Jawan, one of the biggest Indian action movies of the year.
There’s plenty more exciting releases this week too, with A Haunting in Venice now streaming on Hulu, the Italian superhero movie Freaks vs. the Reich on Prime
Video, plus the premiere of The Kill Room and Outlaw Johnny Black from director-star Michael Jai White on VOD.

Here’s everything new to watch this weekend!
</item 21>

<item 22>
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
</item 22>

<item 23>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Add a compelling new roster of characters led by classics like Ryu, Zangief, and Chun-Li, and dazzling newcomers Marisa, Manon, and Kimberly, and it’s clear why
Street Fighter 6 is one of the best games of 2023, regardless of genre. —Michael McWhertor

Related Street Fighter 6 is the ultimate fighting game toolbox

6. Cocoon

Developer: Geometric Interactive

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

I think I’m still trying to wrap my head around Cocoon. On the surface, the game appears to have a relatively simple premise: You play as a buglike creature
that picks up and places glowing orbs to solve puzzles. However, this is where Cocoon hides its brilliant twist. Each orb functions like a world unto itself,
which you can explore, or from which you can extract a new power for your bug.
</item 23>

<item 24>
VTubers have reached their inevitable conclusion (Polygon, 2023-10-19T16:01:50+00:00)
Brands, too: Remember the Tony the Tiger VTuber in August of 2022?

Many creators that jumped on the trend have since stopped using their avatars, but at the start of the COVID-19 pandemic, there was a large increase in VTubers
on Twitch and other streaming platforms, like YouTube, as models and equipment became more accessible to the general public. Twitch has since gone on to
highlight a wide variety of VTubers through its VTuber Takeover promotion, which most recently ran in August. Twitch also reported that VTubing-related content
on the platform shot up by some 350% between January and August 2022. Despite this, some have argued that the VTubing bubble has all but burst.

Polygon is celebrating TwitchCon 2023 with a package of stories covering streaming trends and news from the show. Check it out!

“I do feel that VTubing has become less novel as the market has become more saturated,” says a streamer with agency Nijisanji who is not approved to speak
publicly.
</item 24>

<item 25>
Polygon’s 2023 roundup celebrates a creatively adventurous year across budgets and genres, highlighting Larian’s character-killable RPG, Remedy’s strange and
genre-blending sequel, and Nintendo’s willingness to let players experiment with its iconic series. It praises Lies of P as a standout Soulslike crafted by
Neowiz and Round8, and Tchia for its New Caledonia-inspired setting and inventive ability to transform into animals or objects. Blasphemous 2 also appears on
the list
</item 25>

<item 26>
Polygon argues Thanksgiving suits Spider-Man because his financial strain, loneliness, and everyday struggles make him relatable; holiday meals symbolize mutual
care and belonging. Examples include chaotic dinners in the 2002 film and a warmly rescued feast in *The Spectacular Spider-Man*. The *Spider-Man 2* review
praises fluid traversal, combat, visuals, and Peter–Miles teamwork, while noting Miles more boldly challenges canon. The game remixes familiar stories and
Marvel history but gives limited depth to themes like
</item 26>

<item 27>
Polygon’s 2023 year-so-far games list praises an unnamed $15 story game playable on console, PC, iOS, or Android. It also features Marvel’s Midnight Suns at No.
22, developed by Firaxis for Switch, PlayStation, PC, and Xbox. Though released in 2022, it qualified after narrowly missing that year’s awards list; the editor
says it’s unlike Marvel’s Avengers.
</item 27>

<item 28>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The gameplay didn’t just help me stick with the game, but instead allowed my excitement to bubble over every time I took on a new mission. —Ana Diaz

15. Cyberpunk 2077: Phantom Liberty

Developer: CD Projekt Red

Where to play: PlayStation 5, Windows PC, and Xbox Series X

Like the best DLC, Phantom Liberty does as much to expand on the base game as it does to reframe it. Alongside the sweeping Patch 2.0, which revamped Cyberpunk
2077’s role-playing progression systems, improved its enemy AI, and course-corrected a litany of other details, Phantom Liberty also adds a whole new district
to the dystopian world of Night City, complete with its own spy-thriller storyline.

The resulting Cyberpunk 2077 is not an entirely different beast than the one that was released in 2020, but it is a more evolved one.
</item 28>

<item 29>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
MJ in Spider-Man 2 vs. MJ from Insomniac’s 2018 installment

While there are similarities between the character’s iterations in two titles, a lot of drastic differences are also present. Speaking of similar aspects, the
first game had a mission where Mary gets to use a taser to shock the guards. Well there’s no taser in Spider-Man 2, she’s got a stun gun now.

Then, there are moments of hiding and sneaking past the enemies. In the original game, there were missions like the one in Grand Central Station where MJ had to
stay hidden from a number of Mr. Negative’s demons to defuse a bomb. Similarly, in Spider-Man 2, MJ is seen hiding from the hunters during the ‘Wake Up’ quest.
But what’s actually changed?

Well, the very difference lies in the lack of MJ’s abilities in the first game and how she’s evolved in the second.
</item 29>

<item 30>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
Mary’s gameplay missions end up increasing the overall quality of Spider-Man 2. All things considered, it is great to see Insomniac improving on this aspect
instead of removing it completely.

ADVERTISEMENT Article continues below this ad

Marvel’s Spider-Man 2 is now available on PlayStation 5 worldwide.

Watch This Story: The Console Wars Are Heating Head-to-Head: Xbox and PlayStation Fans Battle Over Which Custom Controller is Better, Starfield or Spider-Man 2?
</item 30>

<item 31>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Peter’s plot involves a retelling of the Venom origin story, with beats that will be recognizable to those even passingly familiar with the Spider-Man mythos.
If Spider-Man 2 is a game of retellings, Peter’s story clings most closely to the canon. If you’ve seen Sam Raimi’s Spider-Man 3, you’ll know the gist of what
to expect when the symbiote finds its way to Peter. It isn’t until the late game that Peter’s story starts pushing more strongly against our canonical memories
and into something more unique to Insomniac.

Miles’ story takes more liberties. Hailey Cooper, Miles’ love interest from his solo game, returns here, taking more of an MJ-esque role and carving out her own
identity separate from Miles’. American Sign Language is featured heavily throughout Miles’ missions because of Hailey’s presence, feeling as natural and
integral to the story as anything from the canon.
</item 31>

<item 32>
Marvel’s Spider-Man 2 substantially improves Mary Jane’s playable missions, which were criticized in the 2018 game for limited, passive stealth. As a Daily
Bugle journalist, MJ now uses a stun gun, performs takedowns, and can flee or hide when discovered—skills partly supported by her training with Sable. Her
missions feel more engaging and purposeful, develop her beyond being Peter’s love interest, and complement rather than overshadow Peter and Miles’ story.
</item 32>

<item 33>
Polygon’s 2023 horror guide spans classic and contemporary films across major streaming platforms. Highlights include *Encounters of the Spooky Kind*, praised
for its colorful, funny, frightening style and influence on *Evil Dead II*; *Alone*, *Annihilation*, *The Thing*, *Us*, and *Little Monsters*; and *Saloum*, a
visually striking Senegalese thriller. Other picks are the found-footage parody *The Scooby-Doo Project* and
</item 33>

<item 34>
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
</item 34>

<item 35>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Like everything else in the Flower Kingdom, a few enemies shift and change in bizarre ways when the Wonder Flower is activated, like Hoppo, the bouncy, round
hippo equivalent that grows in size to create chaos in one of Super Mario Bros. Wonder’s many mesmerizing levels.

All of this weirdness, combined with Nintendo’s platforming expertise, makes Super Mario Bros. Wonder an entrancing romp alone, with friends, or with strangers
online. This is the freshest Mario has felt in decades, and it bodes well for the iconic plumber’s 2D future. —N. Carpenter

3. Alan Wake 2

Developer: Remedy Entertainment

Where to play: PlayStation 5, Windows PC, and Xbox Series X

There’s a body in the forest with a hole in its chest. The forest, like the body, is also missing its heart, and a woman must find both. In each, there are
pages. This is a story, broken into pieces, we learn.
</item 35>

<item 36>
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
</item 36>

<item 37>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
wasn’t consigned to the newcomers, though. Larian Studios, fresh off two years of early-access development and riding the reputation it had garnered from
Divinity: Original Sin 2, saw fit to release a role-playing game in which you can kill off nearly every main character the moment you meet them. Remedy
Entertainment — let’s be honest, this group has always been strange — made a sequel that’s equal parts horrifying, hilarious, fun, and fabulous. And Nintendo?
Well, Nintendo had another banner year. That’s no surprise. The real surprise? It finally let go, and let players toy with the digital molecules of its most
revered series. More on this below.

As the year comes to a close, it’s intoxicating to see developers of all sizes, in every genre, with every tier of budget, mining the depths of interactive
design, branching this way and that as they follow their respective veins of gold. They’re nowhere near the bottom of that particular expanse, of course — and
that’s a heartening thought.
</item 37>

<item 38>
Polygon’s coverage ranges from celebrity stories—including *The Crown*, Britney Spears, Taylor Swift, and the Sphere—to standout 2023 games such as *Hi-Fi
Rush*, *Dredge*, and *Tears of the Kingdom*. It also explores Danny Elfman’s performances, Halloween and horror recommendations, classic and modern noir, and
year-end film picks spanning horror, drama, animation, comedy, and fantasy, alongside TV recommendations.
</item 38>

<item 39>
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
</item 39>

<item 40>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
(If you can get past the Frankenstein-ification of the boroughs, that is. RIP Chelsea.)

There are hints of greater thematic aspirations within Spider-Man 2. Questions about mass incarceration, recidivism, and reintegration into society for formerly
incarcerated people; worries about the surveillance state and what we give up when we engage with modern technology. These things appear, however fleetingly, in
Spider-Man 2, but there isn’t enough time to elaborate on any single one in the unrelenting march of set-piece after glorious set-piece.

But I’m glad they’re there, anyway. Because if we’re going to retell a story, we ought to retell it anew. Canons were made to be broken, and Spider-Man 2 swings
in that direction. With a sequel teed up by the game’s final act, I’m eager to see where Insomniac goes with that momentum. Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct.
</item 40>

<item 41>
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
</item 41>

<item 42>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
With the recent release of Marvel’s Spider-Man 2, Insomniac has witnessed a huge appreciation from fans for delivering a memorable sequel. Not to mention the
epic portrayal of Peter Parker and Miles Morales fighting against some of the strongest villains. But then, there’s MJ as well who has made a comeback from the
first installment. And it’s her arc that has actually received an impressive elevation this time. Especially when considering the poorly received missions
featuring Mary Jane in the original game from 2018.

America’s Favorite Video Today

So what’s actually changed in 2023 that has created a vast difference? There are certain key reasons making Mary Jane in Spider-Man 2 a treat to watch. Not just
from the perspective of her relationship with Peter, but her own missions showcasing a different side this time. One can even call her the third unofficial
superhero in the latest PS5 exclusive.
</item 42>

<item 43>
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
</item 43>

<item 44>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Sound of Freedom

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Crime thriller

Run time: 2h 11m

Director: Alejandro Gómez Monteverde

Cast: Jim Caviezel, Mira Sorvino, Bill Camp

One of the most surprising (and controversial) box-office hits of the year, Sound of Freedom purports to be a true story about stopping child trafficking. The
truth is much more complicated than that.
</item 44>

<item 45>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
But he makes great use of expressive close-ups (often of himself) and shallow focus, with a few creepy It Follows-like shots of blurry figures approaching from
the distance, and a terrifically claustrophobic scene inside an MRI machine. Dalton’s college story, meanwhile, occasionally borders on campus-prank zaniness:
It includes what can only be described as a puke ghost, and there’s one amusing use of the horror movie cliche about the haunted little kid who makes terrifying
drawings of the ghouls only he can see. (Naturally, that kid grows up to become a star pupil in an insufferable freshman art class.)
</item 45>

<item 46>
Polygon’s 2023 year-so-far list praises four inventive puzzle games. *The Talos Principle 2* (PS5, PC, Xbox Series X) pairs philosophical sci-fi about AI
preserving human civilization with light, gravity, and spatial puzzles. *Viewfinder* (PS5, PC) lets players reshape environments using photographs, linking
perspective-based puzzles to a story about truth. *Humanity* (PS4, PS5, PC) evolves from puzzles into tower defense and shoot
</item 46>

<item 47>
Polygon’s 2023 roundup praises Square Enix’s experimental releases, especially *Paranormasight: The Seven Mysteries of Honjo* (#23), a horror mystery set amid
1980s Tokyo urban legends, curses, cults, and deadly rituals. Available on mobile, Switch, and PC, it’s recommended to fans of *Zero Escape* and *Danganronpa*.
The excerpt also highlights *Final Fantasy XVI*: its linear, character-driven story varies in quality,
</item 47>

<item 48>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Over 100 hours later, I’ve leveled up every single character and played all the main story missions and an unknowable number of optional missions, and I’m still
not sick of this combat… or the kooky cast of characters that grows all the time (shoutout to the Deadpool DLC).

No matter how sick of Marvel you might be, give Midnight Suns the chance to win you over with its clever combat. And once you’ve gotten hooked, you might find
yourself sticking around to chuckle at Wolverine attending Blade’s book club (yes, that’s a storyline in this game). It’s worth your time, and you can take that
from me, a person who — again — spent over 100 hours on it. —Maddy Myers

21. Honkai: Star Rail

Developer: Hoyoverse

Where to play: Android, iOS, PlayStation 5, and Windows PC

I have been a... pretty die-hard Genshin Impact player since launch.
</item 48>

<item 49>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
The Kill Room

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Dark comedy thriller

Run time: 1h 38m

Director: Nicol Paone

Cast: Joe Manganiello, Samuel L. Jackson, Uma Thurman

Joe Manganiello stars as a hitman turned artist in this funny comedy about how the worlds of fine art and high crime aren’t so separated after all. When he
turns to art as a method of laundering money, the hitman becomes an unexpected overnight sensation in the high-art scene.
</item 49>

<item 50>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Octopath Traveler 2 leaps across that boundary. In place of the original game’s repetitive level design, monotonous narrative structure, and sometimes awkward
characterization, the sequel demonstrates an expert ability to challenge your expectations at every turn. Yes, your general goal is still to recruit eight
playable characters (hence the name) and follow each of their separate plot threads to their respective conclusions, participating in turn-based battles and
side quests along the way. But said plots vary greatly from character to character, and if you so choose, you can see a handful of characters through several
major plot points before recruiting the whole gang. Octopath Traveler 2 finely toes the line between that comfort food-esque repetition of the best JRPGs, and
the subversive nature of great genre storytelling. —M. Mahardy

12. Dave the Diver

Developer: Mintrocket

Where to play: Nintendo Switch and Windows PC

You could describe Dave the Diver as a fishing game and a restaurant management simulator, and that’d be correct.
</item 50>

<item 51>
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
</item 51>

<item 52>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—PV

7. Street Fighter 6

Developer: Capcom

Where to play: PlayStation 4, PlayStation 5, Windows PC, and Xbox Series X

After getting knocked down — by a self-inflicted punch, no less — with the feeble Street Fighter 5, Capcom has hit the gym and returned stronger than before
with Street Fighter 6. We rightfully called its latest Street Fighter the “ultimate fighting game toolbox” in Polygon’s review; from a robust single-player mode
to solid online modes to a cast of memorable new and returning World Warriors, Street Fighter 6 is Capcom at its most confident.

For newcomers and the lapsed Street Fighter fan wary of jumping into online play, Capcom delivered World Tour mode, a robust, single-player, RPG-lite
beat-’em-up in the vein of Sega’s Yakuza games. In World Tour, players hit the streets of Metro City where, hilariously, everyone in town not only knows how to
fight, but relishes impromptu fisticuffs with strangers. It’s a matter of local pride.
</item 52>

<item 53>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to break free of expectation and canon

Narratively, juggling two Spider-Mans requires a different kind of deftness. Two villains new to the series take center stage — Kraven the Hunter and Venom — as
well as a returning cast of nearly every villain from the previous two games. Without delving into spoilers, a large majority of that cast is sidelined early
on, leaving Kraven and Venom as our principal antagonists, albeit with large roles for returning villains the Lizard (who made a brief appearance in Miles
Morales) and Mister Negative. There are others besides them that should delight comic fans, setting up future conflicts for either expansions or the presumed
Spider-Man 3 to tackle. If what you come to Spider-Man for is spectacle and villainy, Spider-Man 2 has the goods and then some.

As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up.
</item 53>

<item 54>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
But fans see a lot of nuance within that formula, as Anderson’s voice (especially his sense of humor) develops from film to film.

In Asteroid City, his ridiculously meta story-within-a-story sci-fi film about an alien encounter, that voice hones in on the question of art and creativity —
who it’s for, what it brings the artist and the audience, why any form of recognition or acclaim is good enough for one creator while another strains to find
connection and resonance in their work. It’s the kind of film that moves so quickly, and with so little attempt to hold the audience’s hands and tell them what
to feel, that it takes some work to scratch the surface.

But it’s worth diving into the movie’s connections and themes, as a who’s who of actors — many from Anderson’s usual stable, and some debuting here — bounce off
each other, looking for meaning in an isolated desert setting.
</item 54>

<item 55>
Polygon’s 2023 tabletop picks span a dog’s perilous quest, solo-or-group haunted-house horror in *Home*, the oceanic weird-fantasy setting *The Luminant Age*,
and streamlined superhero play in *Marvel Multiverse*. Other highlights: the comic-book critique *Masks of the Masks*; inventive GM tools in *The Monster
Overhaul*; Southeast Asian folklore-inspired *Reach of the Roach God*; accessible, grim *Mörk Borg*; reality-b
</item 55>

<item 56>
Polygon’s 2023 top 50 was chosen through staff voting, advocacy, and debate. Eligible games were released, substantially updated, or newly culturally relevant
in 2023; the eligibility cutoff was Nov. 30. The article begins the list at No. 50 with *Mr. Sun’s Hatbox*, by Kenny Sun, available on Nintendo Switch and
Windows PC.
</item 56>

<item 57>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade. Other Marvel characters have appeared on floats, but only
Spider-Man has been inflated to 80 feet and pulled through the Upper West Side. (That also makes him the only Marvel character to have his head horrifically
torn open by a tree branch.)

From his first comic book appearance, Spider-Man has been a reminder that life is hard and complicated, and being a superhero doesn’t preclude anyone from
experiencing ordinary frustrations, setbacks, and confusion. But no matter how Spider-Man’s Thanksgiving escapades turn out, they remind readers and viewers
that the holiday is about the hope of mutual connection, support, and nurturing. Even if the girl of your dreams is out of reach and the Green Goblin is on your
case, a table, some friends, and Aunt May’s rad turkey might just make everything better for a little while.
</item 57>

<item 58>
Polygon’s eclectic 2023 best-movies list reflects the year’s wide-ranging tastes. Barbie and Oppenheimer—radically different films watched together by many
fans—dominated box offices and cultural conversation, reminding audiences that compelling, passionately told stories can succeed regardless of genre, tone, or
subject.
</item 58>

<item 59>
Polygon’s 2023 roundup highlights several games: In *Fading Afternoon*, aging yakuza Seiji’s cough and cigarettes mark his limited time, which players can spend
fighting, working, or pursuing quieter pleasures. *Suika Game* is an addictive physics-based fruit-drop puzzler. *Hitman Freelancer* makes high-stakes missions
thrilling, with one mistake able to end a run. *Venba*, by Visai Games, is listed for multiple platforms; the excerpt gives
</item 59>

<item 60>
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
</item 60>

<item 61>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct. 20 on PlayStation 5. The game was reviewed using a pre-release download code provided by Sony Interactive
Entertainment. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 61>

<item 62>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Galaxy-spanning faction quests give you plenty to do, but it’s the side quests that really make you feel like the captain in something Star Trek adjacent:
generation ships and superhero hideouts and colonies of clones. There’s good sci-fi here for those willing to make the journey.

It’s true that the game oversold the idea of a galaxy with over 1,000 planets, a number that pales in comparison to the game’s most obvious competitor, No Man’s
Sky. It’s a shame this became so much of the focus thanks to Bethesda’s marketing, because that same focus obscured the absolutely fascinating new game plus
mode at the game’s heart. Consider this: No Man’s Sky is the game that realizes the universe’s infinite number of planets, while Starfield realizes the
universe’s infinite number of possibilities. —Clayton Ashley

33.
</item 62>

<item 63>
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
</item 63>

<item 64>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
But despite an influx of entries in recent years, few have exhibited as much mastery as Blasphemous 2. Building off of the strong roots of the first game,
Blasphemous 2 continues to use Spanish Catholicism as a narrative and aesthetic touchpoint, telling a twisted religious tale that’s about as far from
proselytizing as you can get.

After the success of the first game, the developers have focused on refining the combat, adding multiple weapons and bizarre, hidden customization options that
allow you to take command of how your character rips this world to shreds. The last time I played a 2D Metroidvania with this much polish and charm, it was
Hollow Knight. Blasphemous 2 might not reach those same heights, but it comes damn close. —Russ Frushtick

46. Party Animals

Developer: Recreate Games

Where to play: Windows PC and Xbox Series X

I do not know how Recreate Games managed to render some of the cutest animals I’ve ever seen.
</item 64>

<item 65>
Polygon’s October 2023 list praises *Across the Spider-Verse* as a richly detailed visual feast whose expanded cast and stakes lead to a major cliffhanger,
setting up a promising trilogy finale. Ranked seventh, Hayao Miyazaki’s *The Boy and the Heron* stars Soma Santoki, Masaki Suda, and Ko Shibasaki and was
showing in theaters. The film’s distinctive tactile textures and subtle movement—even in still scenes—make its world feel vivid and
</item 65>

<item 66>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
The game’s narrative remains intact, no matter what. There never occurs a feeling of the devs trying too hard to make it seem like her missions are stretching
out of their boundaries.

Although they are designed well this time but one has to commend Insomniac’s team to keep a limit on not making MJ’s gameplay moments seem forced or going
beyond a certain point. They serve their purpose without affecting the main plot of Marvel’s Spider-Man 2 or overlapping with Peter or Miles’ stories. In a way,
each character has been given a good amount of time to shine. At times, it may feel like MJ’s playable sequences should have been extended. But it’s nice to see
that the devs decided to not do that; sometimes less is more and fine.

Despite Spider-Man 2 being more of a Peter’s story (in its entirety), MJ’s role has been given equal significance too. There’s a visible growth in her arc
especially considering her profession as a journalist.
</item 66>

<item 67>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I also do not know how Recreate made me completely OK with picking up these cute animals and flinging them into black holes, poison clouds, or freezing tundras.
The second the match starts in Party Animals, all those cute fluffy corgis, rabbits, kitties, and ducks become my enemies. I will beat them with a bat until
they can’t wake up anymore, and I won’t think twice about it. Party Animals may have made me a monster? I don’t know.

The Gang Beasts-esque wiggly physics mixed with the cute characters makes for a perfect party game of fluffy fighting. —Julia Lee

Related September games you might have missed

45.
</item 67>

<item 68>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
Coming back to the ‘Wake Up’ mission, she’s seen sneaking past the hunters but she’s also capable of performing Takedowns on them. It wasn’t the case in the
previous title. Her missions have become better now with the devs actually spending time on giving her a chance to fight.

Coming back to the stun gun part, MJ is pretty skilled in using it, during missions like ‘Good Men’, thanks to her training with Sable. Also, now she’s got the
option to even run away and hide when spotted by enemies. The playability factor around her has increased a lot compared to being just an observer, for the most
part, in the first game. That’s the biggest and most visible difference.

Mary Jane and her missions in Spider-Man 2 allow the story to proceed without causing a problem for the central protagonists

The best thing about going through the quests showcasing Mary Jane is that they never try to overpower the ongoing story itself.
</item 68>

<item 69>
Polygon’s coverage highlights Spider-Man’s relatable hardships and Thanksgiving’s symbolism of care and belonging, alongside praise for *Marvel’s Spider-Man
2*’s traversal, combat, visuals, Peter–Miles teamwork, and improved, more capable Mary Jane missions. Its 2023 recommendations span diverse tabletop games and
settings. *Rogue Trader* earns praise for rich writing, choices, companions, and grimdark atmosphere, despite frustrating combat and progression. *Midnight
Suns* rewards patience with tactical
</item 69>

<item 70>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
This is a story, broken into pieces, we learn. One that ended badly before. One that will likely end badly again. Will you still put it together?

Alan Wake 2 is full of words but few are in order. It is set in places of confused geography, full of people who don’t quite belong, in rooms that might be
different each time you enter them. Alan Wake 2 is wrong, and you must make it right, if you can.

Remedy Entertainment’s assured masterpiece is less about stories and more about dreams — the way they can slip from frightening to absurd at a moment’s notice,
about how we can get lost in them, learning from our experiences or succumbing to insecurities. How video games can mimic their shape, or lack thereof.

It is about repetition, and the way we find meaning in stories and people and places by returning to them over and over, wondering if we changed or they did.
</item 70>

<item 71>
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
</item 71>

<item 72>
Polygon’s 2023 roundup, based on recommendations from nearly two dozen tabletop personalities, celebrates the hobby’s growing variety beyond D&D. Picks include
*City of Winter* (immigrant-family journeys), *Dead After Dinner* (comic murder mystery), *Desperation* (card-prompted Gothic stories), *Dungeon Crawl
Classics*, *Mörk Borg*, and *The Wildsea* (cinematic adventures in a vast plant-covered world). Other standouts span solo play, L
</item 72>

<item 73>
The DCEU concludes with *Aquaman and the Lost Kingdom* as James Gunn and Peter Safran build a new DCU alongside separate continuities, including upcoming
Batman, Supergirl, and Swamp Thing projects. Polygon’s eclectic 2023 film ranking used staff ballots, balancing opinion and reach; it highlights *Godzilla Minus
One* (#13), *Infinity Pool* (#41), *The Hunger Games: The Ballad of Songbirds & Snakes* (#46), and
</item 73>

<item 74>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
You play as Peppino Spaghetti, a chef who must race up the pizza tower in order to defeat the existential threat posed by Pizzaface, an enormous floating pizza
that also happens to be sentient. Super normal stuff. To get there, you platform through a series of levels, picking up speed as you zoom through enemies and
obstacles. It’s easy to get into a flow state.

Pizza Tower also beautifully captures the essence of the Wario Land series. The game is delightful to look at, with an irreverent art style that’s referential
to late-’90s and early-2000s cartoons, and absurd enemies and animations. Levels are also chock-full of secret rooms, passageways, and treasures, making it hard
to put down and fun to replay. —N. Clark

Related Pizza Tower is platformer paradise for Wario freaks

37.
</item 74>

<item 75>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 75>

<item 76>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
I played Marvel’s Avengers, too, and this isn’t that. It might seem like it’s going to be at first, because Midnight Suns makes the grave error of introducing
Iron Man and Doctor Strange as its tutorial characters, and these two might just be the most irritating characters in the entire video game. (I have beaten the
game, so I am allowed to make this call.) You must press on and give Midnight Suns time to win you over. Because it has so, so much more to offer than it may
appear in its first few hours.

Picture the romance and humor of Fire Emblem: Three Houses, combined with the high-stakes tactical battles of XCOM 2 — that’s what Midnight Suns becomes in its
mid-game and endgame. It’s a card-based strategy game, and each hero has their own customizable deck. I started off favoring Captain Marvel, Magik, and Blade,
simply because their moves and hilarious dialogue kept me entertained, but I soon realized that every single character has something exciting or unexpected to
bring to the battlefront.
</item 76>

<item 77>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game also sheds its predecessor’s odious Spider-Cop bits in favor of establishing a deeper connection between the Spider-Mans and their city, giving the
game room to breathe while further immersing you in its heroes’ worlds and struggles.

And then there’s the gameplay. For my money, there are few experiences more enjoyable in gaming than swinging around New York City with Spider-Man. It was fun
in the early 2000s, and it’s still fun now. And with a bigger map to explore (and wings to fly, if you so choose to use them), there’s basically no limit to the
fun you can get up to. The deployment of two protagonists is seamless — Peter and Miles play differently, bringing their own stories and desires to the table —
and switching between them is effortless. It’s also the rare open-world game that doesn’t feel bloated with missions and side quests, instead leaving you
wanting more Spider adventures. —PV

7.
</item 77>

<item 78>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Outlaw Johnny Black

Where to watch: Available to rent on Amazon, Apple, and Vudu

Genre: Satirical Western

Run time: 2h 10m

Director: Michael Jai White

Cast: Michael Jai White, Anika Noni Rose, Erica Ash

Michael Jai White’s long-awaited follow-up to Black Dynamite is finally here: a “West-ploitation” movie about an outlaw who pretends to be a preacher and
settles in a new troubled town. The star and director spoke to us at length about the movie and the long road it took to get here.
</item 78>

<item 79>
Polygon’s Nov. 3 weekend guide highlights *Spider-Man: Across the Spider-Verse*, *Jawan*, *Sly*, *Nyad*, *Wingwomen* and *Insidious: The Red Door* on Netflix;
*A Haunting in Venice* and *Quiz Lady* on Hulu; *Freaks vs. the Reich* on Prime Video; *My Big Fat Greek Wedding 3* on Peacock; and *Sympathy for the Devil* on
AMC
</item 79>

<item 80>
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
</item 80>

<item 81>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
Preacher: Cassidy

Preacher, the comic book by Garth Ennis and Steve Dillon — and its subsequent TV adaptation from Sam Catlin, Evan Goldberg, and Seth Rogen — starts with the
basic assumption that God is real, and has walked out on the job. A lot of things are fair game at that point, namely angels, demons, and the like, but it’s
still a shock when you meet Cassidy. A brawling, hard-drinking Irishman that’s already a load of fun when you meet him, Cassidy shoots up the power rankings
when he sinks his teeth into a poor sap, because he’s a vampire.

Spider-Man: The Animated Series: Morbius

Hands down the ballsiest Spidey villain to adapt in a cartoon for children that censors wouldn’t even let use the words “sinister” or “kill,” Morbius — the
Living Vampire — frankly had no business being in a Saturday morning lineup.
</item 81>

<item 82>
The Polygon article praises Wes Anderson’s *Asteroid City*, a fast-moving, highly meta science-fiction story about an alien encounter. Its story-within-a-story
structure explores art and creativity: who art serves, what it gives artists and audiences, and the search for recognition and connection. The film offers
little guidance on how to feel, rewarding viewers who dig into its themes and the interplay of its ensemble cast in an isolated desert setting.
</item 82>

<item 83>
Polygon’s 2023 roundup praises *Marvel’s Midnight Suns* for endlessly engaging combat and its growing, quirky cast, citing over 100 hours spent on its story and
optional missions—including Wolverine joining Blade’s book club and Deadpool DLC. *Honkai: Star Rail* is presented as a gentler alternative for a burned-out
*Genshin Impact* player, with turn-based combat, auto-battles, compact maps, appealing characters, and gacha spending.
</item 83>

<item 84>
Polygon’s 2023 roundup spans horror, thrillers, dramas, animation, comedy, and fantasy, highlighting *Climax*, *The Zone of Interest*, *Barbie*, *Across the
Spider-Verse*, *The Boy and the Heron*, and *Suzume*, among others. Its staff-ballot ranking also features *Godzilla Minus One*, *Infinity Pool*, and *The
Hunger Games: The Ballad of Songbirds & Snakes*. TV recommendations include *Reservation
</item 84>

<item 85>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Whether it’s the upside-down kiss, the death of Uncle Ben or Jefferson Davis, or simply the spider bite that starts it all, Spider-Man 2099 believes that
upholding these canon events, even the painful ones, is key to preserving the stability of each strand of reality. Miles disagrees, believing it is Spider-Man’s
job to resist the seemingly inevitable — to always do what’s right, not simply what’s preordained. The film ends with a promise of pushing back against
Spider-Man 2099, and with it, the established canon.

I was hungry for Spider-Man 2 to push back in a similar way — to treat the established story like Angela Carter repurposing “Little Red Riding Hood” to her
whims, like Michael Cunningham plumbing “Rumpelstiltskin” for a story about the desire to have a child, or like Helen Oyeyemi and her body of work.
</item 85>

<item 86>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The clever folks behind Spider-Man got around the strict content standards of their network with a loophole that might be even creepier than how vampires
normally feed: by giving him little suckers on the palms of his hands that drain victims of “plasma.”

Hilariously, a creative application of vampirism would be how the show would later adapt another villain normally too violent for kids TV: Carnage, a serial
killing symbiote who now “drained” his victims’ “life force” instead of cutting them to bits.

Spider-Man: Across the Spider-Verse: Miguel O’Hara

Miguel O’Hara, the Spider-Man of 2099, is one of Spider-Man: Across the Spider-Verse’s big enigmas. Comics readers will know plenty about his whole deal, but
the movie doesn’t really explain much — except for a brief scene where he’s shown to have fangs, and an offhand reference that he is kind of a vampire? Sure,
he’s a jerk, but he’s still kind of cool.
</item 86>

<item 87>
The best tabletop RPGs we played in 2023 (Polygon, 2023-12-13T15:00:00+00:00)
The game is utterly devoted to giving the players the feeling of playing a hero in the Marvel universe with tons of cool powers and power categories based on
key Marvel heroes like Spider-Man and the Hulk. The system is easy, streamlined, and really carries the four-color comic book flavor. Probably one of the
coolest aspects of the game is that while there is an exhaustive list of Marvel heroes and villains at the back of the book, you can create your own hero with
their own power set and use that “bestiary” of heroic and villainous figures as allies and enemies in your own heroic adventures. For those of us who’ve always
wanted to make their own X-Gene Mutant, Spirit of Vengeance, or Spidersona, this is a must-have book that will bring hours of enjoyment.

Masks of the Masks

Superhero comics, for all their many flaws, remain my life’s great passion.
</item 87>

<item 88>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
3, Nimona, The Starling Girl, Thanksgiving, Guy Ritchie’s The Covenant, The Eight Mountains, The Roundup: No Way Out, The Royal Hotel, Red, White & Royal Blue,
Blue Jean, The Venture Bros.: Radiant Is the Blood of the Baboon Heart, Quiz Lady, Air, Elemental, Extraction 2, Fair Play, Metalocalypse: Army of the Doomstar,
A Haunting in Venice, Fast X, You Hurt My Feelings, The Super Mario Bros. Movie, No One Will Save You, Monster, The Pigeon Tunnel, The Caine Mutiny
Court-Martial, Ant-Man and the Wasp: Quantumania, American Fiction, Maestro, Saw X, Maaveeran, The Creator, The Blackening, The Marvels, Afire, Kandahar,
Crater, Dark Harvest, Ernest & Celestine: A Trip to Gibberitia, Indiana Jones and the Dial of Destiny

Top 50

50.
</item 88>

<item 89>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 89>

<item 90>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
One of the Miles-specific side quests involves learning about the artistic history of Harlem, and it entwines the real-life histories of Josephine Baker,
Langston Hughes, and Charlie Parker with the fictional history of SHIELD and other Marvel properties. An early mission shows off Insomniac’s technical chops
with a section that cleverly borrows a trick from Ratchet & Clank: Rift Apart. Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to
break free of expectation and canon.

[Ed. note: Spoilers follow for Spider-Man: Across the Spider-Verse.]

The recent Spider-Man: Across the Spider-Verse has an obsession with “canon events,” pivotal moments in a Spider-Man’s life that the film’s villain, Spider-Man
2099, is dedicated to maintaining across the multiverse.
</item 90>

<item 91>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
This will be the first appearance of WildStorm canon in live-action film.

Supergirl: Woman of Tomorrow

Just as Superman: Legacy is meant to present a new view of Superman for the DCU, Woman of Tomorrow is being billed as “a science fiction adventure” that
“presents a Supergirl viewers are not used to seeing.” The movie will be based on Tom King’s celebrated Supergirl comics, and will presumably not touch on
anything from the six-year run of Supergirl on The CW starring ​​Melissa Benoist.

Swamp Thing

The recent appearance of Man-Thing in Marvel’s black-and-white special Werewolf by Night suggested there can be space for mainstream superhero comics’
occasional forays into EC Comics-style “weird horror” territory. But it’ll be a while before we get to see what that looks like on the DC side.
</item 91>

<item 92>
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
</item 92>

<item 93>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 93>

<item 94>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Maybe Hollywood as a whole took away the wrong lesson (we’ve seen so many multiverse movies), but Into the Spider-Verse redefined genre staples.

The sequel continues to raise the bar. It’s a little busier than the first, pulling in more characters, more frantic visuals, more emotional throughlines, but
it’s still bold, daring, and unlike anything else in the superhero movie sphere.

As the characters bounce across the multiverse, the animation style shifts, with each character rooted in a different style. Spider-Gwen’s world is rendered
with watercolors, which shift according to the tone of her story. She gets a step up in this movie — a second chance for Gwen Stacy, whose previous iterations
across media have not ended well. Meanwhile, Spider-Punk, the brash counterculture rebel, is made up of collaged bits, and animated against the norm so he
stands out even more. Every frame of the movie is a visual feast, just bursting with lovingly rendered details.
</item 94>

<item 95>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
Everything is filtered through the titular main character Tchia’s eyes, eyes with a special power that allows her to transform into any animals or objects in
her environment. Birds, dolphins, a camera, or rocks… It’s all an option for Tchia.

The game, while clearly inspired by The Legend of Zelda: Breath of the Wild, ends up standing on its own because of the innovative shapeshifting mechanics.
Tchia isn’t as technically polished as a Nintendo title with hundreds of developers; Awaceb has a team of roughly a dozen. Still, it’s hard to innovate in such
a ubiquitous genre, yet Awaceb has managed to do just that with Tchia, making it one of the best games so far this year. —Nicole Carpenter

47. Blasphemous 2

Developer: The Game Kitchen

Where to play: Nintendo Switch, PlayStation 4, PlayStation 5, Windows PC, Xbox One, and Xbox Series X

Long gone are the days when the Metroidvania genre languished untouched for years on end.
</item 95>

<item 96>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
But feeding friends and family is perhaps one of the most humane acts we can pursue. It’s less about the spirit of giving, and more about admitting that people
have innate, basic needs, like food and social comfort, and that those needs are best fulfilled when people work in tandem. Honestly, we should try to do it
more on every other day of the year: The number of people volunteering to help feed the homeless and families in need peaks around November and December, but
that energy needs to be carried through the preceding 10 months, too.

Spider-Man represents these needs, even though very few of us have to balance photojournalist work, a fraught dating life, and pummeling Dr. Octopus. Peter
Parker is often the most financially strapped among his Avengers buddies, and frequently the loneliest, too. Those are recognizable traits among many young
people, even those without radioactive-spider powers. When you’re growing up and trying to figure out the world, it’s easy to feel lost and isolated.
</item 96>

<item 97>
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
</item 97>

<item 98>
Polygon’s 2023 roundup spans inventive puzzles, action, strategy, horror, and heartfelt stories. Highlights include *Hitman Freelancer*’s tense roguelike
missions, *Venba*’s emotionally rich immigrant-family cooking story, *Paranormasight*’s urban-legend mystery, and *Fading Afternoon*’s aging yakuza drama. It
also praises language-deciphering *Chants of Sennaar*, climbing game *Jusant*,
</item 98>

<item 99>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
You play as both the yassified Peter Parker from Spider-Man Remastered and Miles Morales from his eponymous debut in 2020, switching between the two at your
leisure with all the speed afforded by the PlayStation 5’s SSD.

In fact, speed is one of the primary improvements on display in the first PS5-exclusive Spider-Man game. New to the series are web wings, which allow the
Spider-Mans to fly through the city, gliding over rooftops and gaining speed from wind tunnels without needing to rely on buildings, bridges, or other anchors
for web-slinging. (They’re especially useful when crossing the East River into the newly added Brooklyn and Queens.) Web-swinging is faster now as well,
enhancing that ineffable feeling of being Spider-Man as you glide through New York with ease. Whether you’re playing as Miles or Peter, traversing the three
available boroughs is an undeniable joy — so much so that I found myself using fast travel less frequently than in the previous two games, because movement felt
that much more fluid.
</item 99>

<item 100>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Aunt May has just gotten out of the hospital, and even noted jerk “Flash” Thompson has given Peter hell for how awful he’s been acting.

Peter, attempting to make things right, opts to cook the Thanksgiving meal all by himself, but mostly succeeds in ruining the kitchen. No worries — Gwen Stacy
and her father, along with a recuperating Aunt May and her doctor, all help out, and the episode concludes with a pleasant dinner. There are no big turns or
twists, aside from Aunt May revealing that she’s publishing a cookbook. It’s just simple, earned solace in a life marked by chaos. Peter even gets a kiss from
Gwen on his porch, a sequence conducted with a John Hughes sense of satisfying romantic flair.

Various Spider-Man comics have also dabbled in seeing what Thanksgiving looks like when you’re young and arachnid-themed, but real life has associated
Spider-Man with the holiday, too. Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade.
</item 100>
=== END ITEM id=557f2fd24f084e4e ===
