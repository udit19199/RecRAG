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

=== ITEM id=25b092eef45eaae2 ===
Gold sentences and facts:
Sentence 0: Zazie Beetz will be back as Arthur’s neighbor and entirely unwitting love interest, Sophie.
  Fact 0.0: Zazie Beetz will return in the role of Arthur's neighbor.
  Fact 0.1: Zazie Beetz's character Sophie is Arthur's love interest.
  Fact 0.2: Sophie is unwitting about being Arthur's love interest.
Sentence 1: But then, there’s MJ as well who has made a comeback from the first installment.
  Fact 1.0: MJ is also in the new installment.
  Fact 1.1: MJ has made a comeback from the first installment.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
This will be the first appearance of WildStorm canon in live-action film.

Supergirl: Woman of Tomorrow

Just as Superman: Legacy is meant to present a new view of Superman for the DCU, Woman of Tomorrow is being billed as “a science fiction adventure” that
“presents a Supergirl viewers are not used to seeing.” The movie will be based on Tom King’s celebrated Supergirl comics, and will presumably not touch on
anything from the six-year run of Supergirl on The CW starring ​​Melissa Benoist.

Swamp Thing

The recent appearance of Man-Thing in Marvel’s black-and-white special Werewolf by Night suggested there can be space for mainstream superhero comics’
occasional forays into EC Comics-style “weird horror” territory. But it’ll be a while before we get to see what that looks like on the DC side.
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
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
This will be Damian’s first appearance in a live-action film, though the character has appeared in animated form in TV and movies. The continuity of this film
will be separate from Matt Reeves’ planned The Batman trilogy; it’s meant to establish the new DCU continuity for Batman and Robin.

The Authority

The WildStorm imprint — founded as an independent company in 1992 and bought up by DC in 1999 — maintained its own superhero universe separate from DC’s, until
DC shut it down in preparation for its characters to join the mainline DC Universe in the company’s 2011 reboot. In its day, Wildstorm published independent and
creator-owned comics, alongside superhero series like Warren Ellis and Bryan Hitch’s The Authority, about a group of seven heroes with high-concept superpowers,
like the Engineer, a woman with nanotech blood, and Jack Hawksmoor, a man who psychically bonds to cities. This will be the first appearance of WildStorm canon
in live-action film.
</item 4>

<item 5>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game also sheds its predecessor’s odious Spider-Cop bits in favor of establishing a deeper connection between the Spider-Mans and their city, giving the
game room to breathe while further immersing you in its heroes’ worlds and struggles.

And then there’s the gameplay. For my money, there are few experiences more enjoyable in gaming than swinging around New York City with Spider-Man. It was fun
in the early 2000s, and it’s still fun now. And with a bigger map to explore (and wings to fly, if you so choose to use them), there’s basically no limit to the
fun you can get up to. The deployment of two protagonists is seamless — Peter and Miles play differently, bringing their own stories and desires to the table —
and switching between them is effortless. It’s also the rare open-world game that doesn’t feel bloated with missions and side quests, instead leaving you
wanting more Spider adventures. —PV

7.
</item 5>

<item 6>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
The clever folks behind Spider-Man got around the strict content standards of their network with a loophole that might be even creepier than how vampires
normally feed: by giving him little suckers on the palms of his hands that drain victims of “plasma.”

Hilariously, a creative application of vampirism would be how the show would later adapt another villain normally too violent for kids TV: Carnage, a serial
killing symbiote who now “drained” his victims’ “life force” instead of cutting them to bits.

Spider-Man: Across the Spider-Verse: Miguel O’Hara

Miguel O’Hara, the Spider-Man of 2099, is one of Spider-Man: Across the Spider-Verse’s big enigmas. Comics readers will know plenty about his whole deal, but
the movie doesn’t really explain much — except for a brief scene where he’s shown to have fangs, and an offhand reference that he is kind of a vampire? Sure,
he’s a jerk, but he’s still kind of cool.
</item 6>

<item 7>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
One can even call her the third unofficial superhero in the latest PS5 exclusive.

A refreshing take on Mary Jane’s stealth missions makes her a strong character in Marvel’s Spider-Man 2

ADVERTISEMENT Article continues below this ad

In the first title, stepping into MJ’s shoes was a great concept, but the devs somehow couldn’t execute the plan flawlessly. As a result, missions featuring her
as a playable character were heavily criticized by most of the fans. There was nothing too special about those quests whatsoever.

Now, looking at Mary Jane in Marvel’s Spider-Man 2, there’s a very clear difference one can make out. In short, it feels comparing night and day. Being a
journalist at The Daily Bugle, her character is bound to go places in order to investigate mysteries. The first game had such situations, but the sequel
improved on them. It gives MJ a lot more strength instead of being someone who always needs to be rescued in the last moment. But how?
</item 7>

<item 8>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up. Their two stories are threaded together, allowing for randomized
encounters where Peter might show up while you’re playing as Miles (or vice versa), with the two of you tag-teaming a random criminal and slamming them into the
ground in what feels like the world’s least fair fight. And yes, they do the Spider-Man-pointing-at-Spider-Man meme in-game. And yes, it is charming the first
time (though maybe less so the second). The main story sometimes swaps Spider-Mans mid-mission, as in the dramatic opening sequence where Sandman coats the city
in dust as Peter and Miles rush to help firefighters and first responders, with eerie echoes of 9/11. Side missions often allow either Spider-Man to tackle
them, but the main story beats require one or the other, as each hero is allowed his full particularity as a singular Spider-Man.
</item 8>

<item 9>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Spider-Man is the only Marvel character to rate a balloon in the Macy’s Thanksgiving Parade. Other Marvel characters have appeared on floats, but only
Spider-Man has been inflated to 80 feet and pulled through the Upper West Side. (That also makes him the only Marvel character to have his head horrifically
torn open by a tree branch.)

From his first comic book appearance, Spider-Man has been a reminder that life is hard and complicated, and being a superhero doesn’t preclude anyone from
experiencing ordinary frustrations, setbacks, and confusion. But no matter how Spider-Man’s Thanksgiving escapades turn out, they remind readers and viewers
that the holiday is about the hope of mutual connection, support, and nurturing. Even if the girl of your dreams is out of reach and the Green Goblin is on your
case, a table, some friends, and Aunt May’s rad turkey might just make everything better for a little while.
</item 9>

<item 10>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Or, to give a more mass media example, like Star Wars: Visions, which gives creative leeway to a variety of animators and storytellers to play with the very
basics of what makes Star Wars Star Wars.

Spider-Man 2 doesn’t go quite this far, but where it does go is still satisfyingly slant. Wrinkles to critical characters and plot points will keep even
seasoned Spider-fans on their toes. Moreover, it plays like a dream, with smart additions to combat that enhance the power fantasy of being Spider-Man. Each
Spider-Man now has a full arsenal of special moves and gadgets that complement one another, making even the most basic combat encounter feel like a
choreographed ballet of kicks, thwips, and zaps. The game is beautifully rendered, taking full advantage of the newest PlayStation, with such detailed textures
on each unlockable suit that you’d swear they were real, and ray-traced window after ray-traced window in a loving rendition of New York.
</item 10>

<item 11>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
But he makes great use of expressive close-ups (often of himself) and shallow focus, with a few creepy It Follows-like shots of blurry figures approaching from
the distance, and a terrifically claustrophobic scene inside an MRI machine. Dalton’s college story, meanwhile, occasionally borders on campus-prank zaniness:
It includes what can only be described as a puke ghost, and there’s one amusing use of the horror movie cliche about the haunted little kid who makes terrifying
drawings of the ghouls only he can see. (Naturally, that kid grows up to become a star pupil in an insufferable freshman art class.)
</item 11>

<item 12>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Happy Friday, Polygon readers! Each week, we round up the most notable releases to streaming and video rental, highlighting the biggest and best new movies for
you to watch at home.

This week’s biggest debut is Spider-Man: Across the Spider-Verse, which is now streaming on Netflix. That’s not all, as Insidious: The Red Door — the fifth
installment in the Insidious horror franchise — also arrives on the platform this week alongside Jawan, one of the biggest Indian action movies of the year.
There’s plenty more exciting releases this week too, with A Haunting in Venice now streaming on Hulu, the Italian superhero movie Freaks vs. the Reich on Prime
Video, plus the premiere of The Kill Room and Outlaw Johnny Black from director-star Michael Jai White on VOD.

Here’s everything new to watch this weekend!
</item 12>

<item 13>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
You play as both the yassified Peter Parker from Spider-Man Remastered and Miles Morales from his eponymous debut in 2020, switching between the two at your
leisure with all the speed afforded by the PlayStation 5’s SSD.

In fact, speed is one of the primary improvements on display in the first PS5-exclusive Spider-Man game. New to the series are web wings, which allow the
Spider-Mans to fly through the city, gliding over rooftops and gaining speed from wind tunnels without needing to rely on buildings, bridges, or other anchors
for web-slinging. (They’re especially useful when crossing the East River into the newly added Brooklyn and Queens.) Web-swinging is faster now as well,
enhancing that ineffable feeling of being Spider-Man as you glide through New York with ease. Whether you’re playing as Miles or Peter, traversing the three
available boroughs is an undeniable joy — so much so that I found myself using fast travel less frequently than in the previous two games, because movement felt
that much more fluid.
</item 13>

<item 14>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
Coming back to the ‘Wake Up’ mission, she’s seen sneaking past the hunters but she’s also capable of performing Takedowns on them. It wasn’t the case in the
previous title. Her missions have become better now with the devs actually spending time on giving her a chance to fight.

Coming back to the stun gun part, MJ is pretty skilled in using it, during missions like ‘Good Men’, thanks to her training with Sable. Also, now she’s got the
option to even run away and hide when spotted by enemies. The playability factor around her has increased a lot compared to being just an observer, for the most
part, in the first game. That’s the biggest and most visible difference.

Mary Jane and her missions in Spider-Man 2 allow the story to proceed without causing a problem for the central protagonists

The best thing about going through the quests showcasing Mary Jane is that they never try to overpower the ongoing story itself.
</item 14>

<item 15>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
The DC Extended Universe, as DC Comics’ movie and TV line was originally called, has gone through some major growing pains since it launched with Zack Snyder’s
Man of Steel in 2013. Looking for ways to compete with Marvel Comics’ massively popular Marvel Cinematic Universe, DC has repeatedly switched tracks and tactics
on the DCEU, sometimes steering toward a single interconnected universe, then backtracking into a more director-driven plan where movies like Todd Phillips’
Joker could be made without fitting into any specific previous continuity.

In 2023, the Snyderverse is coming to an end, slowly rolling to a halt with movies like Shazam! Fury of the Gods, The Flash, and Blue Beetle, all leading up to
the grand finale of Aquaman and the Lost Kingdom. Once the last bits of the DCEU make their way to theaters, it will be time to usher in a new era of DC movies.
</item 15>

<item 16>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
The game’s narrative remains intact, no matter what. There never occurs a feeling of the devs trying too hard to make it seem like her missions are stretching
out of their boundaries.

Although they are designed well this time but one has to commend Insomniac’s team to keep a limit on not making MJ’s gameplay moments seem forced or going
beyond a certain point. They serve their purpose without affecting the main plot of Marvel’s Spider-Man 2 or overlapping with Peter or Miles’ stories. In a way,
each character has been given a good amount of time to shine. At times, it may feel like MJ’s playable sequences should have been extended. But it’s nice to see
that the devs decided to not do that; sometimes less is more and fine.

Despite Spider-Man 2 being more of a Peter’s story (in its entirety), MJ’s role has been given equal significance too. There’s a visible growth in her arc
especially considering her profession as a journalist.
</item 16>

<item 17>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 17>

<item 18>
The best surprise vampires in things you did not expect to see vampires (Polygon, 2023-11-15T18:02:00+00:00)
Preacher: Cassidy

Preacher, the comic book by Garth Ennis and Steve Dillon — and its subsequent TV adaptation from Sam Catlin, Evan Goldberg, and Seth Rogen — starts with the
basic assumption that God is real, and has walked out on the job. A lot of things are fair game at that point, namely angels, demons, and the like, but it’s
still a shock when you meet Cassidy. A brawling, hard-drinking Irishman that’s already a load of fun when you meet him, Cassidy shoots up the power rankings
when he sinks his teeth into a poor sap, because he’s a vampire.

Spider-Man: The Animated Series: Morbius

Hands down the ballsiest Spidey villain to adapt in a cartoon for children that censors wouldn’t even let use the words “sinister” or “kill,” Morbius — the
Living Vampire — frankly had no business being in a Saturday morning lineup.
</item 18>

<item 19>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
With the recent release of Marvel’s Spider-Man 2, Insomniac has witnessed a huge appreciation from fans for delivering a memorable sequel. Not to mention the
epic portrayal of Peter Parker and Miles Morales fighting against some of the strongest villains. But then, there’s MJ as well who has made a comeback from the
first installment. And it’s her arc that has actually received an impressive elevation this time. Especially when considering the poorly received missions
featuring Mary Jane in the original game from 2018.

America’s Favorite Video Today

So what’s actually changed in 2023 that has created a vast difference? There are certain key reasons making Mary Jane in Spider-Man 2 a treat to watch. Not just
from the perspective of her relationship with Peter, but her own missions showcasing a different side this time. One can even call her the third unofficial
superhero in the latest PS5 exclusive.
</item 19>

<item 20>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
Mary’s gameplay missions end up increasing the overall quality of Spider-Man 2. All things considered, it is great to see Insomniac improving on this aspect
instead of removing it completely.

ADVERTISEMENT Article continues below this ad

Marvel’s Spider-Man 2 is now available on PlayStation 5 worldwide.

Watch This Story: The Console Wars Are Heating Head-to-Head: Xbox and PlayStation Fans Battle Over Which Custom Controller is Better, Starfield or Spider-Man 2?
</item 20>

<item 21>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Peter’s plot involves a retelling of the Venom origin story, with beats that will be recognizable to those even passingly familiar with the Spider-Man mythos.
If Spider-Man 2 is a game of retellings, Peter’s story clings most closely to the canon. If you’ve seen Sam Raimi’s Spider-Man 3, you’ll know the gist of what
to expect when the symbiote finds its way to Peter. It isn’t until the late game that Peter’s story starts pushing more strongly against our canonical memories
and into something more unique to Insomniac.

Miles’ story takes more liberties. Hailey Cooper, Miles’ love interest from his solo game, returns here, taking more of an MJ-esque role and carving out her own
identity separate from Miles’. American Sign Language is featured heavily throughout Miles’ missions because of Hailey’s presence, feeling as natural and
integral to the story as anything from the canon.
</item 21>

<item 22>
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
</item 22>

<item 23>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Elizabeth comes with an open mind, ready to inhabit Gracie and fully understand her. And yet, across Todd Haynes’ May December, we see how nothing is as simple
as Elizabeth — or the audience — thinks. Gracie is always more than meets the eye: more emotional, more aware, more monstrous. And throughout the movie, Haynes
expertly teases out the two women’s mysteries as they each try to craft an identity around the other.

Haynes’ film certainly has callbacks to other, classic movies about selfhood. But in a way, May December feels most in line with something like The Rehearsal,
which also has a lot on its mind about how blurry the line between real life and performance can be, and particularly how traumatic it is to ask kids to behave
like adults. It’s something Melton’s Joe is tragically caught in the middle of, and something May December always has on its mind, even when it feels like it’s
about other things.
</item 23>

<item 24>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
MJ in Spider-Man 2 vs. MJ from Insomniac’s 2018 installment

While there are similarities between the character’s iterations in two titles, a lot of drastic differences are also present. Speaking of similar aspects, the
first game had a mission where Mary gets to use a taser to shock the guards. Well there’s no taser in Spider-Man 2, she’s got a stun gun now.

Then, there are moments of hiding and sneaking past the enemies. In the original game, there were missions like the one in Grand Central Station where MJ had to
stay hidden from a number of Mr. Negative’s demons to defuse a bomb. Similarly, in Spider-Man 2, MJ is seen hiding from the hunters during the ‘Wake Up’ quest.
But what’s actually changed?

Well, the very difference lies in the lack of MJ’s abilities in the first game and how she’s evolved in the second.
</item 24>

<item 25>
Thanksgiving is Spider-Man’s holiday (Polygon, 2023-11-23T16:04:00+00:00)
Sure, everyone in that room is trying to hold things together. Mary Jane wants to impress Norman, Harry wants to impress Norman and Mary Jane, Peter loves Mary
Jane but doesn’t dare hurt Harry, and Aunt May is finishing what’s presumably a dope turkey, in an attempt to care for all of them.

It’s the trying that counts: Life can be hard, weird, and cruel, but while sitting down for a meal with our nearest and dearest, maybe for at least a little
while, we won’t need to have it all figured out.

Not all Spider-Man Thanksgiving dinners end up falling apart, and some succeed in reminding Peter that he isn’t alone. The first season of The Spectacular
Spider-Man ends with a bang: One of Peter’s closest pals, Eddie Brock, has become Venom, and has threatened everyone Peter holds dear. This comes just after
Peter himself was infected by the symbiote, and went through the now-iconic throes of pushing everyone away.
</item 25>

<item 26>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
The Staircase’s Antonio Campos is now the showrunner for the series.

A ‘Black Superman’ movie

DC announced in early 2021 that writer Ta-Nehisi Coates would reboot Superman with a movie that would put a Black man in the title role. Details have been thin
regarding whether this film would tie into an existing DC comics story — for instance, whether this might be a movie outing for temporary Superman successor
Steel or a complete reimagining of the character — but the film was meant to be produced by J.J. Abrams under his Bad Robot imprint. Reportedly the project is
still going forward in the wake of Gunn and Safran’s new slate, but no release date has been announced.

Brave and the Bold

Taking its title from a silver age DC Comic, Brave and the Bold will introduce Batman’s biological son Damian to the DCU — he’s the fifth of Batman’s many
Robins — with a story inspired by Grant Morrison’s interpretation of the character in the Batman and Son run of the Batman comic.
</item 26>

<item 27>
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
</item 27>

<item 28>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
The eight-episode series, produced by Reeves and overseen by Agents of SHIELD writer-producer Lauren LeFranc, is meant as a lead-in for The Batman Part II, so
even though it’s currently undated, expect it before the movie hits.

Arkham Asylum

The actual title for the second of Reeves’ two HBO Max The Batman spinoffs hasn’t been revealed yet, but this one is meant to be a prequel to the movie.
Previously planned as a series about the workings of the Gotham police department, the series mutated in the development stage, and Boardwalk Empire creator
Terence Winter, originally in charge of the series, departed the project. Reeves has described this series as an origin story for characters seen in Arkham in
The Batman, with more of a horror movie or “haunted house” feel. The Staircase’s Antonio Campos is now the showrunner for the series.
</item 28>

<item 29>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct. 20 on PlayStation 5. The game was reviewed using a pre-release download code provided by Sony Interactive
Entertainment. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 29>

<item 30>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Guardians of the Galaxy and Suicide Squad director James Gunn and producer Peter Safran are taking the reins of the newly branded DC Studios, and they’re
bringing a long-term plan to DC with them. The new projects on the DC docket are meant to reboot or reshape DC’s best-known heroes, while reaching into some
deeper corners of the DC canon for more obscure characters. And it’s wrapping up the DCEU era, replacing it with just “the DCU,” a mainline continuity that will
exist alongside other DC film and TV universes. Here’s everything DC is currently planning to put in theaters and on TV screens, in 2023 and well into the
future.

[Ed. note: This story only covers Warner Bros.’ DC projects and doesn’t include The CW’s Arrowverse, which is effectively ending in 2023.]

2023

Aquaman and The Lost Kingdom: Dec.
</item 30>

<item 31>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Dead Boy Detectives

In spite of a series of cancellations and shake-ups at Max, Neil Gaiman confirmed in January 2023 that the streamer’s Sandman comics spinoff Dead Boy Detectives
was actively in production. But that February, the news broke that Max had sold the series to Netflix, because it doesn’t fit with James Gunn’s plans for Warner
Bros. DC content. The series is based on a pair of ghost boys, Charles Rowland and Edwin Paine, who were introduced in Sandman’s Season of Mists storyline and
later got their own 2001 comics miniseries. They also turned up in season 3 of Max’s Doom Patrol series.
</item 31>

<item 32>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
But director and co-writer Matt Reeves found an effective take on the Dark Knight that resonated with audiences and landed solidly at the box office, and DC
immediately greenlit a sequel, again with Robert Pattinson as the Caped Crusader. No plot details are clear yet, though Pattinson and Reeves have been
blue-skying about a lot of things they’d like to do: The Court of Owls storyline, maybe? Mr. Freeze? Calendar Man, for god’s sake?

Undated

The Penguin

HBO Max’s TV spinoff of Matt Reeves’ The Batman is meant to bridge the gap between that movie and Reeves’ sequel, as Penguin (Colin Farrell) solidifies power in
the Gotham underworld immediately after the death of Carmine Falcone (John Turturro) in the movie.
</item 32>

<item 33>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Zazie Beetz will be back as Arthur’s neighbor and entirely unwitting love interest, Sophie.

Creature Commandos

James Gunn is listed as the writer for this seven-episode adult animated series, which will also include Suicide Squad head Amanda Waller. This time, she
“creates a black ops team out of monstrous prisoners.” The team will include Frankenstein’s monster (here called Eric Frankenstein and voiced by David Harbour),
who has a long, complicated DC history of his own. The series is set to star Frank Grillo (Prison Break) as Rick Flag Sr., Maria Bakalova (Guardians of the
Galaxy Vol. 3) as Princess Ilana Rostovic, Indira Varma (Game of Thrones) as the Bride of Frankenstein, and Alan Tudyk (Harley Quinn) as Doctor Phosphorus.
</item 33>

<item 34>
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
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Swamp Thing, a plant-elemental hero who (depending on which comics you’re reading) might or might not be a mutated version of scientist Alec Holland, dates back
to 1971, and was successfully rebooted by Watchmen author Alan Moore in 1984. He’s had several previous screen incarnations, including Wes Craven’s 1982 movie
Swamp Thing, a three-season USA Network Swamp Thing series starting in 1990, and a little-watched, quietly dropped one-season series in 2019. DC Studios says
this movie “will investigate the dark origins of Swamp Thing.”

Booster Gold

DC hasn’t said much about this TV series, which brings the comics’ fan-favorite comic-relief character to the screen for his own adventures. The company’s
logline for the show is just “Booster Gold uses basic technology from the future to pretend to be a superhero in present day” — which is pretty much Booster
Gold’s traditional comics depiction as well.
</item 36>

<item 37>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
But how?

Compared to the lack of interactivity in 2018’s Spider-Man, MJ is now capable of tackling the enemies around her. In the first title, all she could do was to
move from one point to the other. Now, she’s able to do more than that – make pretty good and lethal moves. To be precise, the devs have given MJ a little
firepower, if not in too much capacity. Now, she’s got weapons instead of being clueless in moments of being vulnerable against armed enemies. Yes, she hasn’t
got any superpowers, but she’s got other means to help herself out.

Due to such involvement, players have now got a reason to be more invested into a given mission focusing on MJ. It wasn’t the case at all taking into
consideration her previous iteration in Insomniac’s original game. Mary Jane can now handle the circumstances in her own manner, thus breaking free from the
linear approach of just trying to hide and escape.
</item 37>

<item 38>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 38>

<item 39>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
2024

Joker: Folie à Deux: Oct. 4

Todd Phillips’ acerbic 2019 drama Joker — effectively a DC-themed riff on Martin Scorsese’s King of Comedy — didn’t necessarily call for a sequel. It ends in a
wide-open place that invites viewers to write their own next chapter. But nothing breeds sequels like success, and the first Joker was a billion-dollar hit for
DC during a period where it was struggling to find that kind of payday from any of its properties. It feels like DC may have handed Phillips a blank check and a
free rein — at least, that seems like the best way to explain why the Joker sequel is reportedly a musical thriller with ​​Joaquin Phoenix reprising his role as
Arthur Fleck/the Joker, and Lady Gaga taking on the role of Harley Quinn. Zazie Beetz will be back as Arthur’s neighbor and entirely unwitting love interest,
Sophie.
</item 39>

<item 40>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Maybe Hollywood as a whole took away the wrong lesson (we’ve seen so many multiverse movies), but Into the Spider-Verse redefined genre staples.

The sequel continues to raise the bar. It’s a little busier than the first, pulling in more characters, more frantic visuals, more emotional throughlines, but
it’s still bold, daring, and unlike anything else in the superhero movie sphere.

As the characters bounce across the multiverse, the animation style shifts, with each character rooted in a different style. Spider-Gwen’s world is rendered
with watercolors, which shift according to the tone of her story. She gets a step up in this movie — a second chance for Gwen Stacy, whose previous iterations
across media have not ended well. Meanwhile, Spider-Punk, the brash counterculture rebel, is made up of collaged bits, and animated against the norm so he
stands out even more. Every frame of the movie is a visual feast, just bursting with lovingly rendered details.
</item 40>

<item 41>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
(If you can get past the Frankenstein-ification of the boroughs, that is. RIP Chelsea.)

There are hints of greater thematic aspirations within Spider-Man 2. Questions about mass incarceration, recidivism, and reintegration into society for formerly
incarcerated people; worries about the surveillance state and what we give up when we engage with modern technology. These things appear, however fleetingly, in
Spider-Man 2, but there isn’t enough time to elaborate on any single one in the unrelenting march of set-piece after glorious set-piece.

But I’m glad they’re there, anyway. Because if we’re going to retell a story, we ought to retell it anew. Canons were made to be broken, and Spider-Man 2 swings
in that direction. With a sequel teed up by the game’s final act, I’m eager to see where Insomniac goes with that momentum. Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct.
</item 41>

<item 42>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
One of the Miles-specific side quests involves learning about the artistic history of Harlem, and it entwines the real-life histories of Josephine Baker,
Langston Hughes, and Charlie Parker with the fictional history of SHIELD and other Marvel properties. An early mission shows off Insomniac’s technical chops
with a section that cleverly borrows a trick from Ratchet & Clank: Rift Apart. Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to
break free of expectation and canon.

[Ed. note: Spoilers follow for Spider-Man: Across the Spider-Verse.]

The recent Spider-Man: Across the Spider-Verse has an obsession with “canon events,” pivotal moments in a Spider-Man’s life that the film’s villain, Spider-Man
2099, is dedicated to maintaining across the multiverse.
</item 42>

<item 43>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Whether it’s the upside-down kiss, the death of Uncle Ben or Jefferson Davis, or simply the spider bite that starts it all, Spider-Man 2099 believes that
upholding these canon events, even the painful ones, is key to preserving the stability of each strand of reality. Miles disagrees, believing it is Spider-Man’s
job to resist the seemingly inevitable — to always do what’s right, not simply what’s preordained. The film ends with a promise of pushing back against
Spider-Man 2099, and with it, the established canon.

I was hungry for Spider-Man 2 to push back in a similar way — to treat the established story like Angela Carter repurposing “Little Red Riding Hood” to her
whims, like Michael Cunningham plumbing “Rumpelstiltskin” for a story about the desire to have a child, or like Helen Oyeyemi and her body of work.
</item 43>

<item 44>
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
</item 44>

<item 45>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Lanterns

The 2011 live-action Green Lantern movie (starring Ryan Reynolds as original Green Lantern Hal Jordan) was such a legendary flop it scuttled DC’s plans at the
time for a new interconnected superhero universe, and Reynolds keeps finding new ways to publicly mock the film, especially in his Deadpool movies. This
intergalactic-cop TV series will attempt to revive Hal Jordan for the screen, teaming him up with later Green Lantern John Stewart to “uncover a dark mystery.”

Paradise Lost

This series is set in Wonder Woman’s home island of Themyscira, and DC’s press release says it “focuses on the genesis and political intrigue of an island of
all women.” Sounds a bit like The Lord of the Rings: The Rings of Power, in terms of turning a familiar fantasy story into a political origin story. It’s
unclear as of yet whether Wonder Woman herself will have a role in the story, and whether the series will connect with Patty Jenkins’ Wonder Woman movies.
</item 45>

<item 46>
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
</item 46>

<item 47>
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
</item 47>

<item 48>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Waller

Gunn’s hilarious, heartfelt Suicide Squad spinoff series Peacemaker was greenlit for a second season in February 2022, but Gunn has now said he’s going to have
to put that project on hold for a bit to concentrate on other things — including Waller, the previously untitled Peacemaker spinoff centered on Viola Davis as
no-nonsense supervillain resource broker Amanda Waller. The character, introduced to DC’s movie continuity in David Ayer’s little-loved 2016 version of Suicide
Squad (though she’s been part of the comics continuity since 1986), is one of the few elements of Ayer’s movie that was held over in Gunn’s 2021
reboot/reshuffle movie, called The Suicide Squad. She also turned up for a quick cameo in Black Adam. Now she’s getting her own show — which “features Team
Peacemaker,” so it may feel like a stealth season 2, depending on who from the team winds up on the series.
</item 48>

<item 49>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
Sandman season 2

Netflix announced in November 2022 that its live-action series Sandman, based on Neil Gaiman’s seminal horror-fantasy comic, had been greenlit for a second
season. No date has been announced yet, and given the scale of the visual effects involved in the first season, it’s a fair bet that we won’t see the second
season until late 2024 or early 2025 at the earliest. Given that the first season covered the arcs of the first two Sandman graphic novels, Preludes and
Nocturnes and The Doll’s House (with side stories from the third volume, Dream Country), it’s a fair bet that season 2 will continue with book four, Season of
Mists, the heavily foreshadowed confrontation between Morpheus (Tom Sturridge) and Lucifer (Gwendoline Christie).
</item 49>

<item 50>
The future of DC movies in 2022 and beyond (Polygon, 2023-10-24T15:00:36+00:00)
They also turned up in season 3 of Max’s Doom Patrol series. The initial press release on Dead Boy Detectives said it would have an eight-episode first season,
described as “a fresh take on a ghost story that explores loss, grief, and death through the lens of Edwin Payne (George Rexstrew) and Charles Rowland (Jayden
Revri), two dead British teenagers, and their very alive friend, Crystal Palace (Kassius Nelson).”

Peacemaker season 2

Alongside everything else in this universe with his name on it, Gunn hasn’t forgotten Peacemaker. According to the director, Christopher Smith will be making
his return for season 2, sometime after Gunn wraps production on Superman: Legacy. This likely means that season 2 won’t be coming along until sometime in 2025
or even later, but hey, at least we know it’s out there.
</item 50>
=== END ITEM id=25b092eef45eaae2 ===
