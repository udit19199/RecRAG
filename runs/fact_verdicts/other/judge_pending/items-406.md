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

This file has 5 items.

=== ITEM id=d4281579d2ad9b77 ===
Gold sentences and facts:
Sentence 0: Pinocchio is a 1940 American animated musical fantasy film produced by Walt Disney Productions and based on the Italian children's novel "The Adventures of Pinocchio" by Carlo Collodi.
  Fact 0.0: Pinocchio is a 1940 American film.
  Fact 0.1: Pinocchio is an animated musical fantasy film.
  Fact 0.2: Pinocchio was produced by Walt Disney Productions.
  Fact 0.3: Pinocchio is based on the Italian children's novel 'The Adventures of Pinocchio'.
  Fact 0.4: The novel 'The Adventures of Pinocchio' was written by Carlo Collodi.
Sentence 1:  It was the second animated feature film produced by Disney, made after the success of "Snow White and the Seven Dwarfs" (1937).
  Fact 1.0: Pinocchio was the second animated feature film produced by Disney.
  Fact 1.1: Pinocchio was made after the success of 'Snow White and the Seven Dwarfs'.
  Fact 1.2: Snow White and the Seven Dwarfs is from 1937.
Sentence 2: Home on the Range is a 2004 American animated musical western comedy film produced by Walt Disney Feature Animation and released by Walt Disney Pictures.
  Fact 2.0: Home on the Range is a 2004 American film.
  Fact 2.1: Home on the Range is an animated musical western comedy film.
  Fact 2.2: Home on the Range was produced by Walt Disney Feature Animation.
  Fact 2.3: Home on the Range was released by Walt Disney Pictures.

Retrieved items:
<item 1>
Pinocchio (1940 film)
Pinocchio is a 1940 American animated musical fantasy film produced by Walt Disney Productions and based on the Italian children's novel "The Adventures of
Pinocchio" by Carlo Collodi.

 It was the second animated feature film produced by Disney, made after the success of "Snow White and the Seven Dwarfs" (1937).
</item 1>

<item 2>
The Rescuers
The Rescuers is a 1977 American animated comedy-drama adventure film produced by Walt Disney Productions and first released on June 22, 1977, by Buena Vista
Distribution.

 The 23rd Disney animated feature film, the film is about the Rescue Aid Society, an international mouse organization headquartered in New York City and
shadowing the United Nations, dedicated to helping abduction victims around the world at large.

 Two of these mice, jittery janitor Bernard (Bob Newhart) and his co-agent, the elegant Miss Bianca (Eva Gabor), set out to rescue Penny (Michelle Stacy), an
orphan girl being held prisoner in the Devil's Bayou by treasure huntress Madame Medusa (Geraldine Page).
</item 2>

<item 3>
Disney's Adventures of the Gummi Bears
Disney's Adventures of the Gummi Bears is an American animated television series that first aired in the United States from 1985 to 1991.

 The series was the first animated production by Walt Disney Animation Television, and loosely inspired by the gummy bear candies; Disney CEO Michael Eisner was
struck with inspiration for the show when his son requested the candies one day.

 The series premiered on NBC on September 14, 1985, and aired there for four seasons.

 The series moved to ABC for one season from 1989 to 1990 (airing alongside "The New Adventures of Winnie the Pooh" as the "Gummi Bears-Winnie the Pooh Hour"),
and concluded on September 6, 1991 as part of the Disney Afternoon television syndication package.

 Of the series' 65 shows, 30 were double-features, consisting of two 11-minute cartoons, thereby bringing the series total to 94 distinct episodes overall.
</item 3>

<item 4>
Pinocchio (1957 TV-musical)
Pinocchio, a 1957 television production of "Pinocchio", is a live (and live-action) musical version starring Mickey Rooney in the title role of the puppet who
wishes to become a real boy.

 Based on the novel by Carlo Collodi which also inspired the classic Walt Disney animated film, this version featured a now-forgotten new score by Alec Wilder
and William Engvick.

 It was telecast once on NBC as a television special, and, as far as is known, never rebroadcast by NBC, or even restaged with a different cast as was Rodgers
and Hammerstein's "Cinderella".

 Nor has it ever been issued on VHS or DVD.

 Other notable actors who appeared in the special included Walter Slezak (as Geppetto), Fran Allison (as the Blue Fairy), Martyn Green (as the Fox), Jerry
Colonna (as a Ringmaster), and Stubby Kaye as a Town Crier, a role he repeated in Wilder and Engvick's 1958 television musical, "Hansel and Gretel".

 "Pinocchio" was directed by noted Broadway choreographer Hanya Holm.
</item 4>

<item 5>
Walt Disney Pictures
Walt Disney Pictures, Inc. is an American film production company and a subsidiary of Walt Disney Studios, owned by The Walt Disney Company.

 The division is based at the Walt Disney Studios in Burbank, California, and is the main producer of live-action feature films within the Walt Disney Studios
unit.

 It took on its current name in 1983.

 Today, in conjunction with the other units of Walt Disney Studios, Walt Disney Pictures is classified as one of Hollywood's "Big Six" film studios.

 Films produced by Walt Disney Animation Studios and Pixar Animation Studios are also released under this brand.
</item 5>

<item 6>
Bambi
Bambi is a 1942 American animated film directed by David Hand (supervising a team of sequence directors), produced by Walt Disney and based on the book "Bambi,
a Life in the Woods" by Austrian author Felix Salten.

 The film was released by RKO Radio Pictures on August 13, 1942, and is the fifth Disney animated feature film.
</item 6>

<item 7>
Walt Disney Pictures, founded under that name in 1983, produces live-action films; Walt Disney Studios Motion Pictures distributes Disney studio releases,
succeeding Buena Vista (1953–2007). Disney highlights include *Bambi* (1942), *Pinocchio* (1940), and the 1989–99 Renaissance, spanning ten animated films from
*The Little Mermaid* to *Tarzan*. Buddy Baker scored several Disney films. Other entries cover Mickey and Donald, the
</item 7>

<item 8>
Meet the Robinsons
Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios and released by Walt Disney
Pictures on March 30, 2007.

 The 47th Disney animated feature film, it was released in standard and Disney Digital 3-D versions.

 The film is loosely based on characters from the children's book "A Day with Wilbur Robinson", by William Joyce.

 The voice cast includes Jordan Fry, Wesley Singerman, Harland Williams, Tom Kenny, Steve Anderson, Laurie Metcalf, Adam West, Tom Selleck, and Angela Bassett.

 It was the first film released after John Lasseter became chief creative officer of Walt Disney Animation Studios.
</item 8>

<item 9>
Walt Disney's Treasury of Classic Tales
Walt Disney's Treasury of Classic Tales is an American Sunday comic strip, which ran in newspapers from 13 July 1952 until 15 February 1987.

 Each story adapted a different Disney film, such as Darby O'Gill and the Little People, Peter Pan, or Davy Crockett.

 It was run in relatively few papers with 58 in 1957 and 55 in 1966 and was principally a vehicle for promoting new and re-released Disney films.
</item 9>

<item 10>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 10>

<item 11>
Home on the Range (2004 film)
Home on the Range is a 2004 American animated musical western comedy film produced by Walt Disney Feature Animation and released by Walt Disney Pictures.

 The 45th Disney animated feature film, it was the last 2D animated Disney film released until "The Princess and the Frog" in 2009.

 Named after the popular country song of the same name, "Home on the Range" features the voices of Roseanne Barr, Judi Dench, Jennifer Tilly, Cuba Gooding Jr.,
Randy Quaid, and Steve Buscemi.

 The film is set in the Old West, and centers on a mismatched trio of dairy cows—brash, adventurous Maggie; prim, proper Mrs. Caloway; and ditzy, happy-go-lucky
Grace.

 The three cows must capture an infamous cattle rustler named Alameda Slim for his bounty in order to save their idyllic farm from foreclosure.

 Aiding them in their quest is Lucky Jack, a feisty, peg-legged rabbit, but a selfish horse named Buck, eagerly working in the service of Rico, a famous bounty
hunter, seeks the glory for himself.
</item 11>

<item 12>
Off His Rockers
Off His Rockers is an animated short film produced by Walt Disney Feature Animation and released in 1992.

 It was released theatrically accompanying the film "Honey, I Blew Up the Kid".

 The film started as a side project of director Barry Cook, who, at the time, was working at Walt Disney Feature Animation Florida.

 Starting with a core of six people, the project ended up involving most of the Florida studio's staff of 73 (and some in California), all of whom "donated"
their time to the project beyond their official duties.
</item 12>

<item 13>
Return to Never Land
Return to Never Land (also known as Peter Pan 2 or Peter Pan In: Return to Never Land) is a 2002 American animated musical fantasy-adventure film produced by
Walt Disney Television Animation, and released by Walt Disney Pictures and distributed by Walt Disney Studios Motion Pictures.

 The film is a sequel to Walt Disney Feature Animation 1953 film "Peter Pan", It is based on J. M. Barrie's novel "Peter and Wendy", and had a worldwide gross
of $109 million.
</item 13>

<item 14>
The Apple Dumpling Gang Rides Again
The Apple Dumpling Gang Rides Again is a 1979 American comedy-western film produced by Walt Disney Productions and a sequel to "The Apple Dumpling Gang" (1975),
starring the comedy duo of Tim Conway and Don Knotts reprising their respective roles as Amos and Theodore.

 The film also stars Tim Matheson, Harry Morgan, and Kenneth Mars.

 Ruth Buzzi appears in a small cameo as a wild farsighted woman.

 Robert Totten, who directed installments of "Gunsmoke", also had a small part in the film.
</item 14>

<item 15>
Toy Story
Toy Story is a 1995 American computer-animated buddy comedy adventure film produced by Pixar Animation Studios for Walt Disney Pictures.

 The directorial debut of John Lasseter, "Toy Story" was the first feature-length computer-animated film and the first feature film produced by Pixar.

 Taking place in a world where anthropomorphic toys pretend to be lifeless whenever humans are present, the film's plot focuses on the relationship between
Woody, an old-fashioned pullstring cowboy doll (voiced by Tom Hanks), and Buzz Lightyear, an astronaut action figure (voiced by Tim Allen), as they evolve from
rivals competing for the affections of Andy, their owner, to friends who work together to be reunited with Andy as his family prepares to move to a new home.

 The screenplay was written by Joss Whedon, Andrew Stanton, Joel Cohen and Alec Sokolow, based on a story by Lasseter, Pete Docter, Stanton and Joe Ranft.

 The film features music by Randy Newman, and was executive-produced by Steve Jobs and Edwin Catmull.
</item 15>

<item 16>
The Rescuers Down Under
The Rescuers Down Under is a 1990 American animated comedy-drama adventure film produced by Walt Disney Feature Animation and released by Walt Disney Pictures
on November 16, 1990.

 The 29th Disney animated feature film, the film is the sequel to the 1977 animated film "The Rescuers", which was based on the novels of Margery Sharp.

 Set in the Australian Outback, the film centers on Bernard and Bianca traveling to Australia to save a boy named Cody from a villainous poacher in pursuit of
an endangered bird of prey.
</item 16>

<item 17>
Get a Horse!
Get a Horse!

 is a 2013 American 3D animated slapstick comedy short film, produced by Walt Disney Animation Studios.

 Combining black-and-white hand-drawn animation and color CGI animation, the short features the characters of the late 1920s "Mickey Mouse" cartoons, and
features archival recordings of Walt Disney in his posthumous role as Mickey Mouse.

 It is the first original Mickey Mouse theatrical animated short since "Runaway Brain" (1995), and the first appearance of Oswald the Lucky Rabbit in a Disney
animated production in 85 years.
</item 17>

<item 18>
Mickey's Christmas Carol
Mickey's Christmas Carol is a 1983 American animated featurette produced by Walt Disney Productions and released by Buena Vista Distribution.

 It was directed and produced by Burny Mattinson.

 The cartoon is an adaptation of Charles Dickens' "A Christmas Carol", starring Scrooge McDuck as Ebenezer Scrooge.

 Many other Disney characters, primarily from the Mickey Mouse universe, "Robin Hood", and "The Adventures of Ichabod and Mr. Toad", were cast throughout the
film.
</item 18>

<item 19>
List of Walt Disney Pictures films
This is a list of films released theatrically under the Walt Disney Pictures banner (known as that since 1983, with "Never Cry Wolf" as its first release) and
films released before that under the former name of the parent company, Walt Disney Productions (1929–1983).

 Most films listed here were distributed in the United States by the company's distribution division, Walt Disney Studios Motion Pictures (formerly known as
Buena Vista Distribution Company [1953–1987] and Buena Vista Pictures Distribution [1987–2007]).

 The Disney features produced before "Peter Pan" (1953) were originally distributed by RKO Radio Pictures, and are now distributed by Walt Disney Studios Motion
Pictures.
</item 19>

<item 20>
The entries span adult animation, comedy, drama, westerns, science fiction, family films, and television. Ralph Bakshi’s *Fritz the Cat* (1972), the first U.S.
animated feature rated X, and *Fire and Ice* (1983) contrast with his live-action *Cool and the Crazy*. Disney titles include *The Apple Dumpling Gang* films,
*Darby O’Gill*, and *Home on the Range*. Other franchises include *The Naked
</item 20>
=== END ITEM id=d4281579d2ad9b77 ===

=== ITEM id=ea233d3eae62367b ===
Gold sentences and facts:
Sentence 0: Talking Heads were an American rock band formed in 1975 in New York City and active until 1991.
  Fact 0.0: Talking Heads were an American rock band.
  Fact 0.1: Talking Heads were formed in 1975.
  Fact 0.2: Talking Heads were formed in New York City.
  Fact 0.3: Talking Heads were active until 1991.
Sentence 1:  is a surf rock group that formed in Auburn, Alabama, in the early 1990s and came to prominence over the following decade.
  Fact 1.0: The group is a surf rock group.
  Fact 1.1: The group formed in Auburn, Alabama.
  Fact 1.2: The group formed in the early 1990s.
  Fact 1.3: The group came to prominence over the following decade.

Retrieved items:
<item 1>
The Best of Talking Heads
The Best of Talking Heads is a 2004 greatest hits album by Talking Heads, released by Sire/Rhino/Warner Bros., and contains in all 18 tracks, from the beginning
to the end of Talking Heads' history.

 It was released the same day (August 17, 2004) as the expanded reissue of "The Name of This Band Is Talking Heads".

 The album charted at number 87 on the ARIA Charts and charted at number 96 on the Ultratop Charts in Belgium.
</item 1>

<item 2>
Man or Astro-man?
Man or Astro-man?

 is a surf rock group that formed in Auburn, Alabama, in the early 1990s and came to prominence over the following decade.
</item 2>

<item 3>
Motion City Soundtrack
Motion City Soundtrack was an American rock band that formed in Minneapolis, Minnesota in 1997.

 The band's line-up consisted of vocalist and guitarist Justin Pierre, lead guitarist Joshua Cain, keyboardist Jesse Johnson, bassist Matthew Taylor, and
drummer Tony Thaxton.

 Over the course of their nearly twenty-year career, the group toured heavily and released six studio albums, the majority on independent label Epitaph Records.

 The band's sound, at times described as pop punk or emo, made notable use of the Moog synthesizer.
</item 3>

<item 4>
No Talking, Just Head
No Talking, Just Head is an album released in 1996 by The Heads, a band composed of Jerry Harrison, Tina Weymouth, and Chris Frantz of Talking Heads, joined by
a variety of guest singers.

 Its name may be seen as an allusion to the fact that Talking Heads' former vocalist, David Byrne, is the only member not involved.
</item 4>

<item 5>
Talking Heads: 77
Talking Heads: 77 is the debut album by the American rock band Talking Heads, released in September 1977.

 The single "Psycho Killer" reached No. 92 on the Billboard Hot 100 Chart.

 In 2003, the album was ranked No. 290 on "Rolling Stone" magazine's The 500 Greatest Albums of All Time list.
</item 5>

<item 6>
Head Automatica
Head Automatica is an American rock band from Long Island, New York fronted by Daryl Palumbo (also of Glassjaw).
</item 6>

<item 7>
Motion City Soundtrack discography
The following is the discography of Motion City Soundtrack, an American rock band that formed in Minneapolis, Minnesota in 1997.

 The band's line-up consisted of vocalist and guitarist Justin Pierre, lead guitarist Joshua Cain, keyboardist Jesse Johnson, bassist Matthew Taylor, and
drummer Tony Thaxton.

 Over the course of their nearly twenty-year career, the group toured heavily and released six studio albums, the majority on independent label Epitaph Records.

 The band's sound, at times described as pop punk or emo, made notable use of the Moog synthesizer.
</item 7>

<item 8>
New World Man
"New World Man" is a track from the 1982 album "Signals" by Canadian rock band Rush.

 The song was the last and quickest composed song on the album, stemming from a suggestion by then-Rush producer Terry Brown to even out the lengths of the two
sides of the cassette version.

 It went to #1 (on the "RPM" national singles chart) in Canada, where it remained for two weeks in October 1982.

 Less successful in the United States, it nonetheless remains Rush's only American Top 40 hit, peaking at #21 on the "Billboard" singles chart for three weeks
in October and November 1982.

 It also topped the "Billboard" Top Tracks chart for two weeks (their first single to do so).

 "New World Man" also reached #42 in the UK; a remixed version released as a double A-side with "Countdown" later reached #36 in the UK in early 1983.
</item 8>

<item 9>
Method Man
Clifford Smith (born April 1, 1971), better known by his stage name Method Man, is an American rapper, record producer, and actor.

 He is known as a member of the East Coast hip hop collective Wu-Tang Clan.

 He is also one half of the hip hop duo Method Man & Redman.

 He took his stage name from the 1979 film "Method Man".

 In 1996, he won a Grammy Award for Best Rap Performance by a Duo or Group, for "I'll Be There for You/You're All I Need to Get By", with American R&B
singer-songwriter Mary J. Blige.
</item 9>

<item 10>
The Agents (English band)
The Agents were a post-punk band formed in 1980 in Bristol, England.

 The band formed from the remnants of several bands that were playing the American Military bases circuit in Europe in the 1970s.

 The band were based in Mannheim, Germany and the lineup consisted of vocalist Swig (real name Richard Snow), guitarist Dave Libby, bassist Larry Burr and
drummer Nick Bahra.

 The band were known for an exciting live act and built up a big following in Europe.

 In 1981 they released "Everybody's Gonna Be Happy", a single printed in green vinyl with a gatefold sleeve.

 The album (of the same name), release the same year on Teldec, produced by Ingo Schantz.
</item 10>

<item 11>
Talking Heads
Talking Heads were an American rock band formed in 1975 in New York City and active until 1991.

 The band comprised David Byrne (lead vocals, guitar), Chris Frantz (drums), Tina Weymouth (bass), and Jerry Harrison (keyboards, guitar).

 Described by critic Stephen Thomas Erlewine as "one of the most critically acclaimed bands of the '80s," the group helped to pioneer new wave music by
integrating elements of punk, art rock, funk, and world music with avant-garde sensibilities and an anxious, clean-cut image.
</item 11>

<item 12>
Manimal Vinyl
Manimal Vinyl is a Calabasas based record label founded in 2006 by experimental musician and fashion stylist, Paul Beahan.

 They were originally known as a psychedelic folk label that makes semi-annual tribute records for worldwide charities, having eventually switched to dance
music and progressive underground.

 They are the label who has release debut records from act ranging from Warpaint to Bat for Lashes and exclusive singles from Moby, Duran Duran, Carla Bruni,
Edward Sharpe and the Magnetic Zeros.

 In 2008, they founded the annual Manimal Festival in Pioneertown, California which ran from 2008-2010.

 The festival has featured line-ups with Edward Sharpe and the Magnetic Zeros, Warpaint, Ariel Pink and papercranes.

 Manimal has offices in Los Angeles and New York City.
</item 12>

<item 13>
Afrodiziak
In 1984 and 1985 they performed on Madness's albums "Keep Moving" and "Mad Not Mad" respectively, also appearing in the video for the Madness single "Sweetest
Girl".

 Also in 1985, they performed backing vocals on the first two songs on Howard Jones' second album, "Dream Into Action", both of which ("Things Can Only Get
Better" and "Life in One Day") became worldwide hit singles; later that year, they went on tour as part of Jones' band.

 Other acts the group sang backup for include Japan, Ian Gillan, Aztec Camera, Maxi Priest, Aswad, Sam Brown, and Julia Fordham.

 Besides "The Tube", Afrodiziak also appeared on "Top of the Pops", "The Old Grey Whistle Test", "Solid Gold", and "American Bandstand".

 They performed live at the Montreux Jazz Festival, Live Aid Japan, Red Nose Day of Charity, and the first Free Nelson Mandela Concert.
</item 13>

<item 14>
More Songs About Buildings and Food
More Songs About Buildings and Food is the second studio album by the American rock band Talking Heads, released in July 1978.

 The album was the first of three Talking Heads LPs produced by collaborator Brian Eno.

 It saw the group move musically toward a danceable style, crossing singer David Byrne's unusual delivery with new emphasis on the rhythm section (made up of
bassist Tina Weymouth and drummer Chris Frantz).
</item 14>

<item 15>
Berlin (band)
Berlin is an American new wave band.

 The group was formed in Orange County in 1979 by John Crawford (bass guitar).

 Band members included Crawford, Terri Nunn (vocals), David Diamond (keyboards), Ric Olsen (guitar), Matt Reid (keyboards) and Rod Learned (drums).

 The band gained mainstream-commercial success in the early 1980s with singles including "The Metro", "Sex (I'm A..

.)

", "No More Words" and then in the mid 1980s with the chart-topping single "Take My Breath Away" from the 1986 film "Top Gun".
</item 15>

<item 16>
Myron (duo)
Myron is a Swiss pop-rock duo based singing in English language and made up of lead singer Emanuel "Manu" Gut (also widely known by his stage name Manu-L) and
songwriter, guitarist and bass player Chris Haffner.

 The two met while working as studio musicians and they formed the band in 2003, in Basel, Switzerland.

 The band signed with Columbia Records of Sony BMG in 2007, and has released four albums and a number of singles that charted in Switzerland, with the single
"One Step Closer" being their biggest hit.

 The duo's sound is primarily soft contemporary rock with a definite melodic twist, and soul and pop/country influences.

 The duo that performs its concerts with a full live band including drummer, guitarist and keyboardist is signed to the Columbia Records label, part of Sony
Music Entertainment.
</item 16>

<item 17>
Motion City Soundtrack, a Minneapolis rock band formed in 1997, released six studio albums over nearly 20 years, blending pop punk/emo with prominent Moog
synthesizers. Justin Pierre wrote most of the band’s 107 recorded songs, including nine covers. Key releases include *Commit This to Memory* (2005), produced by
Mark Hoppus; *Even If It Kills Me* (2007), shaped by Pierre’s struggles with addiction; *My Dinosaur Life* (
</item 17>

<item 18>
Talking Heads Africa
Talking Heads (Africa) was introduced in Cape Town in 2008 as part of the Infecting the City public art festival.

 Talking Heads has four core components that form the project.

 These include: developing a platform for conversation and exchange with and between experts; creating a network of African thought leaders; shooting
mini-documentaries that define these leaders and their contributions; developing the tools to make this model work in cities all over the African continent.
</item 18>

<item 19>
Road to Nowhere
"Road to Nowhere" is a rock song written by David Byrne for the 1985 Talking Heads album "Little Creatures."

 It also appeared on "Best of Talking Heads", "", the "Once in a Lifetime" box set and the "Brick" box set.

 The song was released as a single in 1985 and reached number 25 on the Billboard Mainstream Rock Tracks and number 6 in the British, German and South African
singles charts.

 It also made number 8 on the Dutch Top 40.
</item 19>

<item 20>
Manimal Vinyl
Manimal has offices in Los Angeles and New York City.

 In 2015, Manimal signed on with legendary avant-garde artist Yoko Ono to release the highly anticipated sequel to 2007's "Yes, I'm A Witch" with "Yes, I'm A
Witch Too" which features collaborations and remixes from Death Cab for Cutie, Miike Snow, Penguin Prison, Moby, Peter Bjorn and John, Cibo Matto, and Sparks.
</item 20>
=== END ITEM id=ea233d3eae62367b ===

=== ITEM id=27b427b0c9c968f9 ===
Gold sentences and facts:
Sentence 0: Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece . It first aired on ITV in the United Kingdom on 26 September 2010 , and on PBS in the United States on 9 January 2011 , as part of the Masterpiece Classic anthology . Six series have been made , the sixth airing in the autumn of 2015 in the UK and Ireland , and in January 2016 in the United States . On 26 March 2015 , the sixth series was confirmed to be the final series , with the final episode airing in the UK on 25 December 2015 on ITV . During the course of the programme , 52 episodes of Downton Abbey aired over six series .
  Fact 0.0: Downton Abbey is a British period drama television series.
  Fact 0.1: Downton Abbey was created by Julian Fellowes.
  Fact 0.2: Downton Abbey was co-produced by Carnival Films and Masterpiece.
  Fact 0.3: Downton Abbey first aired on ITV in the United Kingdom on 26 September 2010.
  Fact 0.4: Downton Abbey first aired on PBS in the United States on 9 January 2011.
  Fact 0.5: The PBS airing was part of the Masterpiece Classic anthology.
  Fact 0.6: Six series of Downton Abbey have been made.
  Fact 0.7: The sixth series aired in the autumn of 2015 in the UK and Ireland.
  Fact 0.8: The sixth series aired in January 2016 in the United States.
  Fact 0.9: On 26 March 2015, the sixth series was confirmed to be the final series.
  Fact 0.10: The final episode of Downton Abbey aired in the UK on 25 December 2015 on ITV.
  Fact 0.11: 52 episodes of Downton Abbey aired over six series.

Retrieved items:
<item 1>
The references document *Downton Abbey* episode listings, BARB weekly audience rankings for ITV and its HD/+1 channels in 2011–2013, and ratings methodology
(seven-day consolidated data for series 1–5; 28-day data for 2014–15 Christmas specials). A 2015 Metro report said the show would end after its sixth series.
</item 1>

<item 2>
List of Downton Abbey episodes
Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 52 `` The Finale '' Michael Engler Julian Fellowes 25
December 2015 ( 2015 - 12 - 25 ) 11.22 29 September -- 31 December 1925 : Carson fumbles serving dinner when his hands begin shaking , suffering from an
unspecified hereditary disease his family called ' the palsy ' . Thomas secures a job with an elderly couple with a staff of only three , but is unhappy there .
Edith offers to expand Spratt 's magazine column to a whole page ; Denker discovers Spratt 's secret , and tries to get him dismissed by revealing it to the
Dowager Countess , but she finds the column jolly amusing and keeps him on . Molesley leaves service when the Headmaster offers him a teaching position , plus a
cottage ; upon parting , he and Baxter finally express their mutual romantic affection . Lord Merton tells Isobel he suffers from pernicious anaemia , but still
wants to marry her .
</item 2>

<item 3>
List of Downton Abbey episodes
45 Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 16 `` Christmas at Downton Abbey '' Brian Percival
Julian Fellowes 25 December 2011 ( 2011 - 12 - 25 ) 12.11 Series 3 ( 2012 ) ( edit ) ITV confirmed the commissioning of a third series on 3 November 2011 . It
entered production in early 2012 , and began airing 16 September 2012 on ITV and aired in the United States beginning 6 January 2013 . Series 3 No . overall No.
in series Title Directed by Written by Original air date UK viewers ( millions ) 17 `` Episode One '' Brian Percival Julian Fellowes 16 September 2012 ( 2012 -
09 - 16 ) 11.43 7.9 ( PBS ) March / April 1920 . Cora 's mother , Martha Levinson , sweeps into Downton for Matthew and Mary 's wedding , aggravating the
Dowager Countess ( among others ) with her critical and `` revolutionary '' American way of seeing things .
</item 3>

<item 4>
List of Downton Abbey episodes
List of Downton Abbey episodes - Wikipedia List of Downton Abbey episodes Jump to : navigation , search This article 's plot summaries may be too long or
excessively detailed . Please help improve them by removing unnecessary details and making them more concise . ( January 2016 ) ( Learn how and when to remove
this template message ) Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece .
It first aired on ITV in the United Kingdom on 26 September 2010 , and on PBS in the United States on 9 January 2011 , as part of the Masterpiece Classic
anthology . Six series have been made , the sixth airing in the autumn of 2015 in the UK and Ireland , and in January 2016 in the United States . On 26 March
2015 , the sixth series was confirmed to be the final series , with the final episode airing in the UK on 25 December 2015 on ITV . During the course of the
programme , 52 episodes of Downton Abbey aired over six series .
</item 4>

<item 5>
List of Downton Abbey episodes
overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 26 `` Episode One '' David Evans Julian Fellowes 22 September 2013
( 2013 - 09 - 22 ) 11.96 February 1922 . Six months on , a distraught Lady Mary mourns Matthew , and feels little motherly love for baby George , now six months
old . Lord Grantham and Branson dispute the management of the estate and struggle to pay death duties . Miss O'Brien suddenly leaves to serve Lady Flintshire ,
on her way to India . Needing a maid in a hurry , Cora hires former maid Edna , who has trained as a lady 's maid , on the strength of the reference which Tom
persuaded Mrs Hughes to give her ; Carson and Mrs Hughes see trouble ahead , and warn Tom to keep his distance . Miss West , the nanny of George and Sybbie ,
Mary 's son and Tom 's daughter , respectively , acts insolently with Thomas , and the underbutler lets Cora know of her tendency to leave them to their own
devices .
</item 5>

<item 6>
*Downton Abbey* is a British period drama created by Julian Fellowes and co-produced by Carnival Films and Masterpiece. It premiered on ITV in 2010 and on PBS
in 2011. The series ran for six seasons and 52 episodes, concluding with a Christmas special broadcast in the UK on 25 December 2015. The article lists the
episodes and provides series-overview information.
</item 6>

<item 7>
List of Downton Abbey episodes
With the future of Downton hanging in the balance , Mary and the Dowager Countess conspire to show Downton at its grandest to persuade Mrs Levinson to give
Downton more money and save them from financial ruin . Their attempts are impeded by the oven breaking down , giving Mrs Levinson a chance to take over running
the party herself in radical fashion . She reveals , when finally asked for help , that though she will `` entertain them in New York '' she can not provide
them with money , as her own late husband tied it up in the estate , much as Violet 's did . She tells them they have to adapt to the changing world , and
states her intent to return to America . Meanwhile downstairs , O'Brien and Thomas wage war against one another due to Alfred 's recent promotion to valet to
Matthew , whilst Mrs Levinson 's maid takes a shine to Alfred . Mrs Hughes faces a cancer scare that she shares only with Mrs Patmore and Doctor Clarkson , and
Isobel Crawley finds that Ethel has become a prostitute .
</item 7>

<item 8>
List of Downton Abbey episodes
Emmys.com . Archived from the original on 13 April 2013 . Retrieved 28 October 2012 . Jump up ^ Duncan , Amy ( 29 January 2015 ) . `` Downton Abbey ' to be axed
after the sixth series in 2015 with cast members already looking for jobs in the US ' '' . Metro ( British newspaper ) . Retrieved 26 March 2015 . Jump up ^
Series 1 -- 5 based on 7 - day consolidated ratings data from BARB . Christmas Special ( 2014 ) -- Christmas Special ( 2015 ) based on 28 - day consolidated
ratings data from BARB . ^ Jump up to : Weekly Top 10 Programmes Broadcasters ' Audience Research Board Jump up ^ `` Weekly Top 30 Programmes : ITV1 w / e 25
September 2011 '' . Broadcasters ' Audience Research Board . Retrieved 3 October 2011 . Jump up ^ `` Weekly Top 10 Programmes : ITV1 HD w / e 25 September 2011
'' . Broadcasters ' Audience Research Board .
</item 8>

<item 9>
*Downton Abbey*, Julian Fellowes’s six-season period drama (52 episodes), aired on ITV from 2010 to 2015 and on PBS from 2011. The material outlines episode
plots, production, renewals and BARB ratings across its series and Christmas specials; audiences often exceeded 10 million in the UK, while PBS’s Season 3
premiere drew a record 7.9 million. Series 5 began in 1924 amid political change and family troubles. *The
</item 9>

<item 10>
List of Downton Abbey episodes
Michael Gregson is about to depart for Germany ; if he becomes a German citizen , he may be able to divorce his insane wife . Lady Rosamund discovers that Edith
spent the night with Gregson , and warns her about damaging her reputation . Lord Gillingham follows Mary back from London and proposes marriage . She refuses ,
saying she is still grieving Matthew 's death . 30 5 `` Episode Five '' Philip John Julian Fellowes 20 October 2013 ( 2013 - 10 - 20 ) 11.39 May 1922 . Alfred
applies to a chef training program at The Ritz , under Escoffier , but is turned down . Carson considers re-hiring Mr Molesley if Alfred leaves , but Molesley ,
unhappy at being demoted to a footman , dithers too long over the offer , and loses the opportunity . Thomas pressures Cora 's new lady 's maid , Baxter , to
spy on everyone for him . When a tenant farmer dies owing significant back rent , Mary and Tom want to end the lease and run the farm themselves .
</item 10>

<item 11>
List of Downton Abbey episodes
After the party , Mary sees Rose and Jack kissing in the servants ' hall . Government inspectors arrive to inspect the estate : Mr Napier , an old friend of
Lady Mary , and Mr Blake , an acerbic liberal who politely clashes with her . 32 7 `` Episode Seven '' Ed Hall Julian Fellowes 3 November 2013 ( 2013 - 11 - 03
) 11.93 July 1922 . Robert leaves for America to bail Cora 's playboy brother out of trouble . Mary , told by Mrs Hughes about what happened to Anna , persuades
Robert to take Thomas with him as his valet instead of Bates , leaving Bates to support Anna . The Dowager Countess falls ill with bronchitis , and is nursed by
a selfless Isobel , who cheerfully ignores her patient 's snippy comments . Tom attends a council meeting to pursue his passion for politics , and meets a
chirpy young woman . Mary and Mr Blake inspect the newly arrived pigs ; finding them dehydrated and near death , they haul buckets of water together , getting
muddy and exhausted , though rather enjoying it .
</item 11>

<item 12>
The references document *Downton Abbey* episode listings, ITV audience figures for broadcasts in 2012–13 across standard, HD, and +1 channels, ITV’s November
2012 commission of a fourth series, and reporting on the 2012 Christmas special and Julian Fellowes’s comments about season four. Sources include BARB, ITV,
*Radio Times*, and CBS News/ET Online.
</item 12>

<item 13>
List of Downton Abbey episodes
Series 6 No . overall No. in series Title Directed by Written by Original air date UK viewers ( millions ) 44 `` Episode One '' Minkie Spiro Julian Fellowes 20
September 2015 ( 2015 - 09 - 20 ) 10.32 April 1925 . Big changes are afoot . Robert anticipates having to cut costs and reduce staff , worrying Carson . Mrs
Hughes , nervous she will be embarrassed when performing her wifely duties after marrying Carson , asks Mrs Patmore to sound him out ; after much embarrassment
, Carson says he expects them to have a full marriage , which reassures Mrs Hughes . The local hospital is threatened with a take - over by the larger County
Hospital ; the board is split , with Violet objecting , and Isobel approving in the name of efficiency . Rita Bevan , a former chambermaid at the hotel where
Mary and Lord Gillingham stayed , attempts to blackmail Mary by exposing their tryst .
</item 13>

<item 14>
List of Downton Abbey episodes
He and Cora take her into their bed to comfort her in her final hours . 42 8 `` Episode Eight '' Michael Engler Julian Fellowes 9 November 2014 ( 2014 - 11 - 09
) 10.44 1924 : Everyone is in London for Rose and Atticus 's wedding , but the atmosphere is awkward ; Rose 's mother , Lady Flintshire , disapproves because
Atticus is Jewish , while Atticus 's father does not approve of his son marrying outside the faith . Lady Flintshire is especially antagonistic and unpleasant
to everyone , including her husband , whom she is divorcing . She attempts to sabotage the wedding with staged photographs of Atticus with a prostitute , whose
advances he actually refused . On the wedding day , Lady Flintshire informs Atticus 's father of her divorce , but Atticus 's mother intervenes , warning her
husband to stay silent . Inspector Vyner calls Anna to take part in an identity parade at Scotland Yard , and it is at first unclear whether she has been picked
out by a witness .
</item 14>

<item 15>
The references document *Downton Abbey* episode ratings and renewals. UK audience figures come from Broadcasters’ Audience Research Board listings for ITV1,
ITV1 HD and ITV1+1 in late 2011 and September 2012. ITV confirmed a third series in November 2011. In January 2013, the PBS Season 3 premiere drew a record 7.9
million viewers—nearly double Season 2’s 4.2 million and roughly four times PBS
</item 15>

<item 16>
List of Downton Abbey episodes
Molesley and Baxter take a photo of Bates to different pubs in York , and find the one where he had lunch on the day in question , proving he was not in London
when Green was killed . The witness who identified Anna becomes uncertain , and she is released on bail . A big Christmas party is held for the Downton
household . It also serves as a goodbye party for Tom , who has found work as a writer in America and will be taking his daughter Sybbie with him . Bates
returns and enjoys a tender reunion with Anna . During a private break , Violet confesses to Isobel that she and Prince Kuragan had attempted to run away
together . Series 6 ( 2015 ) ( edit ) The sixth series premiered on 20 September 2015 in the UK and on 3 January 2016 in the United States . This series was the
last , the 2015 Christmas special titled `` The Finale '' . Due to increasingly popular ratings worldwide , a film is said to be in production . Series 6 No .
overall No.
</item 16>

<item 17>
List of Downton Abbey episodes
33 11 `` Episode Four '' Brian Kelly Julian Fellowes 9 October 2011 ( 2011 - 10 - 09 ) 11.30 12 5 `` Episode Five '' Brian Kelly Julian Fellowes 16 October 2011
( 2011 - 10 - 16 ) 11.59 13 6 `` Episode Six '' Andy Goddard Julian Fellowes 23 October 2011 ( 2011 - 10 - 23 ) 11.33 14 7 `` Episode Seven '' James Strong
Julian Fellowes 30 October 2011 ( 2011 - 10 - 30 ) 12.26 15 8 `` Episode Eight '' James Strong Julian Fellowes 6 November 2011 ( 2011 - 11 - 06 ) 12.45
Christmas special No .
</item 17>

<item 18>
Series 5 of *Downton Abbey* began on ITV on 21 September 2014 and PBS on 4 January 2015. In Episode One, set in February 1924, Robert and Carson dislike the new
Labour government. Carson agrees to lead the village war-memorial committee if Robert is its patron. Edith remains distressed by Michael Gregson’s disappearance
and her separation from daughter Marigold, raised by tenant farmers. Mrs Hughes also persuades Carson to wade
</item 18>

<item 19>
The list covers *Downton Abbey* episodes from 2011–2015. Series 2 episodes 4–8 aired weekly from 9 October to 6 November 2011, written by Julian Fellowes and
directed by Brian Kelly, Andy Goddard or James Strong; reported audiences ranged from 11.30 to 12.45 million. Series 3–6 each had eight episodes plus a
Christmas special, airing September–November and on 25 December, with listed
</item 19>

<item 20>
List of Downton Abbey episodes
Christmas special No . overall Title Directed by Written by Original air date UK viewers ( millions ) 34 `` The London Season '' Jon East Julian Fellowes 25
December 2013 ( 2013 - 12 - 25 ) 9.4 August 1923 : The Granthams move to their London residence for Rose 's debutante ball and presentation at court , bringing
most servants . They are joined by Cora 's brother , Harold , and mother , Martha , from the United States . Lord Gillingham and Mr Blake attend , both still
courting Mary , and mutually antagonistic . Tom and Thomas initially remain at Downton . Tom unexpectedly meets with Sarah Bunting , who asks for a tour of
Downton Abbey . When they go to the upstairs gallery , Thomas sees them and later in London tells Lord Grantham about the incident , insinuating Tom took Sarah
to a bedroom . Tom later tells Lord Grantham the truth of the matter .
</item 20>
=== END ITEM id=27b427b0c9c968f9 ===

=== ITEM id=55f2f74e3ec6c5ef ===
Gold sentences and facts:
Sentence 0:  The tour accompanied the release of the piano-based album "In the Running" and featured pared-back versions of his hits, album tracks, and The Beatles cover "Come Together".
  Fact 0.0: The tour accompanied the release of the piano-based album 'In the Running'.
  Fact 0.1: The tour featured pared-back versions of his hits.
  Fact 0.2: The tour featured pared-back versions of his album tracks.
  Fact 0.3: The tour featured a pared-back version of The Beatles cover 'Come Together'.
Sentence 1:  The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
  Fact 1.0: The song reached the top of the charts in the United States.
  Fact 1.1: The song peaked at No. 4 in the United Kingdom.

Retrieved items:
<item 1>
Grow Some Funk of Your Own
"Grow Some Funk of Your Own" is a song by Elton John.

 It was released as a single in 1976 and comes from his album "Rock of the Westies".

 It shared its A-side status with "I Feel Like a Bullet (In the Gun of Robert Ford)".

 The song is considered to be one of John's heavier rock songs.

 The song went to #14 on the "Billboard" Hot 100, but in Britain broke a five-year run of successful singles by failing to reach the Top 50 despite extensive
radio play.

 Although the singles chart listed only "Funk" and not "Bullet", the latter song was given equal billing in later "Billboard" singles chart books.
</item 1>

<item 2>
Live Acoustic America
Live Acoustic America is an acoustic live recording of classic Howard Jones songs, released in 1996.

 It was recorded in Los Angeles to a sell out crowd and features Carol Steele on percussion.

 The acoustic tour travelled the world, with Jones playing venues in Europe, the USA and Jamaica.

 The tour accompanied the release of the piano-based album "In the Running" and featured pared-back versions of his hits, album tracks, and The Beatles cover
"Come Together".
</item 2>

<item 3>
Basie's Beatle Bag
Basie's Beatle Bag is a 1966 studio album by Count Basie and his orchestra, arranged by Chico O'Farrill.

 Basie released a second album of Beatles songs, "Basie on the Beatles", in 1969.
</item 3>

<item 4>
25 or 6 to 4
"25 or 6 to 4" is a song written by the American musician Robert Lamm, one of the founding members of the rock/jazz fusion band Chicago.

 It was recorded in 1969 for their second album, "Chicago", with Peter Cetera on lead vocals.

 The album was released in January 1970 and the song was edited and released as a single in June of that same year, climbing to number four on the U.S.
"Billboard" Hot 100 chart and number seven on the UK Singles Chart.

 It was the band's first song to reach the top five in the U.S.

 This recording features an electric guitar solo using a wah-wah pedal by Chicago guitarist Terry Kath, and a lead vocal line in Aeolian mode.

 It has been included in numerous Chicago compilation albums.
</item 4>

<item 5>
You Keep Me Hangin' On
"You Keep Me Hangin' On" is a 1966 song written and composed by Holland–Dozier–Holland.

 It first became a popular "Billboard" Hot 100 number one hit for the American Motown group The Supremes in late 1966.

 The rock band Vanilla Fudge covered the song a year later and had a top ten hit with their version.

 British pop singer Kim Wilde covered "You Keep Me Hangin' On" in 1986, bumping it back to number one on the "Billboard" Hot 100 in June 1987.

 The single reached number one by two different musical acts in America.

 In the first 32 years of the "Billboard" Hot 100 rock era, “You Keep Me Hangin' On” became one of only six songs to achieve this feat.

 In 1996, country music singer Reba McEntire's version reached number 2 on the US "Billboard" Hot Dance Club Play chart.
</item 5>

<item 6>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 6>

<item 7>
Afrodiziak
In 1984 and 1985 they performed on Madness's albums "Keep Moving" and "Mad Not Mad" respectively, also appearing in the video for the Madness single "Sweetest
Girl".

 Also in 1985, they performed backing vocals on the first two songs on Howard Jones' second album, "Dream Into Action", both of which ("Things Can Only Get
Better" and "Life in One Day") became worldwide hit singles; later that year, they went on tour as part of Jones' band.

 Other acts the group sang backup for include Japan, Ian Gillan, Aztec Camera, Maxi Priest, Aswad, Sam Brown, and Julia Fordham.

 Besides "The Tube", Afrodiziak also appeared on "Top of the Pops", "The Old Grey Whistle Test", "Solid Gold", and "American Bandstand".

 They performed live at the Montreux Jazz Festival, Live Aid Japan, Red Nose Day of Charity, and the first Free Nelson Mandela Concert.
</item 7>

<item 8>
Afrodiziak
Afrodiziak was a British singing group composed of Caron Wheeler, Claudia Fontaine, and later Naomi Thompson, that was active in the 1980s.

 As a duo, Wheeler and Fontaine were best known for performing backing vocals on The Jam's final single "Beat Surrender" in 1982 (with whom they also performed
on their final tour) and Elvis Costello's 1983 album "Punch the Clock", especially its single, the international hit "Everyday I Write the Book".

 After the addition of a third member, Naomi Thompson, they went on to sing for acts such as Heaven 17 and Howard Jones.

 Afrodiziak performed backing vocals on the hit single Free Nelson Mandela, including the a cappella intro, staging it at The Tube (Channel4) in March 1984.

 Heaven 17's 1984 album, "How Men Are", featured them prominently, especially on the singles "Sunset Now" and "And That's No Lie".
</item 8>

<item 9>
Luton Airport (song)
Let's put the record straight on "Luton Airport" it was born out of an advert for Campari featuring Loraine Chase and other 'Celebrity' Actors.

 It was written off the back of the advert cashing in on its success .

 It was produced by Dave Dee at WEA records.

 The lead singer was not Dina Payne but a top TV dancer named Bee Rowley who worked with many of the leading TV choreographers of the 80's including Geoff
Richer, Nigel Lithco and Arlene Phillips- Dina along with two other girls in the group supplied the backing vocals.

 Cats UK with Bee Rowley as lead singer made a follow up cover version of " Sixteen Looking for Love" which failed to reach the charts.

 The group was disbanded.

 Despite their appearances on "T.O.P and making revenue from sales none of the 'Group received a penny for their hard work and time fronting and performing the
record because as often the song writers (NOT Dave Dee - the producer) took their royalties but didn't the artists.
</item 9>

<item 10>
Come Together
"Come Together" is a song by the Beatles written primarily by John Lennon and credited to Lennon–McCartney.

 The song is the opening track on the album "Abbey Road" and was also released as a single coupled with "Something".

 The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
</item 10>

<item 11>
Abbey Road, London
Abbey Road is a thoroughfare in the borough of Camden and the City of Westminster in London, running roughly northwest to southeast through St. John's Wood,
near Lord's Cricket Ground.

 It is part of the B507 road.

 This road is best known for the Abbey Road Studios and the 1969 album, "Abbey Road", by The Beatles.
</item 11>

<item 12>
Beatles (song)
"Beatles", written by Sven Olov Bagge and Claes Bure, was the song that, performed by Swedish dansband Forbes, won the Swedish Melodifestivalen 1977.

 The song's lyrics are about the popular 1960s British rock group the Beatles and include the phrase "Yeah, yeah, yeah" as an homage to the Beatles song "She
Loves You".

 Forbes took the song to the United Kingdom for the Eurovision Song Contest 1977, with Anders Berglund as conductor.

 The audience cheered at the song, not unexpectedly since the contest took place in the United Kingdom, but the jury had another opinion.

 The song finished last, with only two points, from West Germany.
</item 12>

<item 13>
One Acoustic Night
One Acoustic Night is the third album live by the German hard rock band Bonfire.

 It was released in 2005 by E-M-S Music and is a two-disc album that is a live acoustic performance in Germany.

 It also features a studio song dedicated to the victims of the tsunami disaster in Thailand, recorded in English, German and Spanish.

 Chris Limburg and Thomas Streck were guest musicians that helped with the live performance, which is all in German.

 A DVD was released at the same time of the acoustic performance.
</item 13>

<item 14>
Basie on the Beatles
Basie on the Beatles is an album by pianist and bandleader Count Basie featuring performances recorded in late 1969 and released on the short-lived Happy Tiger
label.

 It was Basie's second album of Beatles' compositions following 1966's "Basie's Beatle Bag" and featured liner notes by Ringo Starr.
</item 14>

<item 15>
Luton Airport (song)
The Cats UK Group sort expensive legal advise out of their own pockets only to find any legal challenge would be both costly and a waste of time because the
'Songs Writers' ??

 would bankrupt the title company before making payment.

 Such were the realities and the tricks of the trade in glamorous music industry of that time for four hard working hopeful young girls in their early twenties!

 ... The Songs Writers ??

continued to ... write and have had entries accepted for the Eurovision Song Contest in the past "Luton Airport" is a 1979 song by Cats U.K..

 It made #22 on the UK Singles Chart after being featured in an advert for Campariand not the #9 as Deena Payne, who provided the vocals for the song, would
like to believe:
</item 15>

<item 16>
Baby, Stop Crying
"Baby, Stop Crying" is a song written by Bob Dylan, released in the summer of 1978 as a single and in a longer album version on "Street Legal".

 It was performed live only during his big-band worldwide tour of 1978.

 The song charted at #13 in the UK and was a top-ten song in much of Europe, although it failed to chart in the United States.
</item 16>

<item 17>
On Top of Old Smoky
"On Top of Old Smokey" is a traditional folk song of the United States.

 As recorded by The Weavers, the song reached the pop music charts in 1951.

 It is catalogued as Roud Folk Song Index No. 414.

 In one version the first verse is the following; for more on the words see below.
</item 17>

<item 18>
Range Life (song)
The single was not commercially released in the USA; it was issued by the band's UK label at the time, Big Cat.

 Both B-sides are outtakes from the "Crooked Rain, Crooked Rain" sessions and are included on the 2004 of that album.

 This song was one of many to be included in the group's greatest hits album "".
</item 18>

<item 19>
Back in the High Life Again
"Back in the High Life Again" is a 1986 single written by Steve Winwood and Will Jennings and performed by Winwood.

 The single was included on his album "Back in the High Life" and included backing vocals by James Taylor as well as a prominent mandolin played by Winwood.

 "Back in the High Life Again" was Winwood's second number one on the Adult Contemporary chart.

 The single stayed at number one for three weeks and went to number 13 on the "Billboard" Hot 100.
</item 19>

<item 20>
McLemore Avenue
McLemore Avenue is a 1970 album by Booker T. & the M.G.s, consisting entirely of mostly instrumental covers of songs from the Beatles' album "Abbey Road"
(released only months earlier, in September 1969).

 The title and cover are an homage to the Beatles album, 926 East McLemore Avenue being the address of the Stax Studios in Memphis, as Abbey Road was for EMI
Studios in London, which was soon renamed Abbey Road Studios.
</item 20>
=== END ITEM id=55f2f74e3ec6c5ef ===

=== ITEM id=1cb11e83b769ebc6 ===
Gold sentences and facts:
Sentence 0: William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story writer.
  Fact 0.0: William Somerset Maugham was born 25 January 1874.
  Fact 0.1: William Somerset Maugham died 16 December 1965.
  Fact 0.2: William Somerset Maugham is better known as W. Somerset Maugham.
  Fact 0.3: William Somerset Maugham was British.
  Fact 0.4: William Somerset Maugham was a playwright.
  Fact 0.5: William Somerset Maugham was a novelist.
  Fact 0.6: William Somerset Maugham was a short story writer.
  Fact 0.7: William Somerset Maugham's name includes the post-nominal CH.
Sentence 1:  He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
  Fact 1.0: W. Somerset Maugham was among the most popular writers of his era.
  Fact 1.1: W. Somerset Maugham was reputedly the highest-paid author during the 1930s.
Sentence 2: Thomas Merton, O.C.S.O. (January 31, 1915 – December 10, 1968) was an American Catholic writer, theologian and mystic.
  Fact 2.0: Thomas Merton, O.C.S.O., was born January 31, 1915.
  Fact 2.1: Thomas Merton died December 10, 1968.
  Fact 2.2: Thomas Merton was an American Catholic writer.
  Fact 2.3: Thomas Merton was a theologian.
  Fact 2.4: Thomas Merton was a mystic.
Sentence 3:  In 1949, he was ordained to the priesthood and given the name Father Louis.
  Fact 3.0: In 1949, Thomas Merton was ordained to the priesthood.
  Fact 3.1: Thomas Merton was given the name Father Louis.

Retrieved items:
<item 1>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 1>

<item 2>
William Pynchon
William Pynchon (October 11, 1590 – October 29, 1662) was an English colonist and fur trader in North America best known as the founder of Springfield,
Massachusetts, USA.

 He was also a colonial treasurer, original patentee of the Massachusetts Bay Colony, and the iconoclastic author of the New World's first banned book.

 An original settler of Roxbury, Massachusetts, Pynchon became dissatisfied with that town's notoriously rocky soil and in 1635, led the initial settlement
expedition to Springfield, Hampden County, Massachusetts, where he found exceptionally fertile soil and a fine spot for conducting trade.

 In 1636, he returned to officially purchase its land, then known as "Agawam."

 In 1640, Springfield was officially renamed after Pynchon's home village, now a suburb of Chelmsford in Essex, England — due to Pynchon's grace following a
dispute with Hartford, Connecticut's Captain John Mason over, essentially, whether to treat local natives as friends or enemies.

 (Pynchon was a man of peace and also very business-minded — thus he advocated for friendship with the region's natives.)
</item 2>

<item 3>
Godwin Birchenough
The Very Reverend Godwin Birchenough (27 October 1880, Macclesfield, Cheshire – 3 March, 1953) was the only son of Walter Edwin Birchenough and was the grandson
of John Birchenough, a prominent Macclesfield silk manufacturer.

 Godwin Birchenough, who was also a nephew of Sir Henry Birchenough, the President of the British South Africa Company, was educated at Rugby and Oriel College,
Oxford.

 Birchenough was ordained in 1905 and was Vicar of Moor Allerton between 1913 and 1921.

 He became an honorary Canon of Chelmsford Cathedral in 1933 and in 1941 became Dean of Ripon Cathedral, becoming Dean Emeritus in 1951.

 An eminent author, he was also vice chairman of the Additional Curates Society between 1934 and 1944.

 Godwin Birchenough married Edith, daughter of Ernest Keay in 1912, he died on 3 March 1953.
</item 3>

<item 4>
The Razor's Edge (1946 film)
The Razor's Edge is the first film version of W. Somerset Maugham's 1944 novel of the same name.

 It was released in 1946 and stars Tyrone Power, Gene Tierney, John Payne, Anne Baxter, Clifton Webb, Herbert Marshall, with a supporting cast including Lucile
Watson, Frank Latimore and Elsa Lanchester.

 Marshall plays Somerset Maugham.

 The film was directed by Edmund Goulding.
</item 4>

<item 5>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 5>

<item 6>
Michael Moorcock
Michael John Moorcock (born 18 December 1939) is an English writer, primarily of science fiction and fantasy, who has also published literary novels.

 He is best known for his novels about the character Elric of Melniboné, a seminal influence on the field of fantasy in the 1960s and 1970s.
</item 6>

<item 7>
Somerset Maugham Award
The Somerset Maugham Award is a British literary prize given each May by the Society of Authors.

 It is awarded to the best writer or writers of a book published in the past year who is under the age of 35.

 The prize was instituted in 1947 by William Somerset Maugham and thus bears his name.

 The award is to be spent on foreign travel.

 The total fund for each year is £12,000.
</item 7>

<item 8>
Paul Burbridge
John Paul Burbridge was the Dean of Norwich in the latter part of the 20th century (1983-1995).

 Born on 21 May 1932, he was educated at The King's School, Canterbury and King's College, Cambridge, New College, Oxford, and Wells Theological College.

 After National Service with the Royal Artillery, he was ordained to a curacy at Eastbourne Parish Church in 1959.

 In 1962 he was appointed vicar choral and chamberlain at York Minster.

 He was appointed residentiary canon precentor at York Minster in 1966.

 In 1976 he was appointed Archdeacon of Richmond and canon residentiary at Ripon Cathedral, a post he held until his appointment as Dean of Norwich in 1983
(F.S.A).
</item 8>

<item 9>
List of works about Thomas Merton
The following is a list of works about Thomas Merton, publications about Thomas Merton, the Trappist monk from Abbey of Gethsemani.

 The bibliography is organized into categories.

 A separate list of works by Thomas Merton is also available.
</item 9>

<item 10>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 10>

<item 11>
Dick Herrick
The Very Rev Richard William Herrick (3 December 1913 - 5 May 1981) was an eminent Anglican priest in the 20th century.

 He was educated at King Edward VI School Retford and Leeds University and was initially a civil servant.

 He was ordained after a period of study at the College of the Resurrection, Mirfield in 1940.

 he held curacies at Duston and Portsea, Portsmouth before being appointed Vicar of St Michael’s, Northampton in 1947, a post he held for a decade.

 He was then a Canon Residentiary of Chelmsford Cathedral until 1978 when he was appointed Provost of Chelmsford.

 He died in post.
</item 11>

<item 12>
International Thomas Merton Society
The International Thomas Merton Society, founded in 1987, is a learned society which studies the works of American Catholic writer and mystic Thomas Merton.

 It sponsors conferences and co-publishes a journal, "The Merton Seasonal".

 The society and the Thomas Merton Center are located at Bellarmine University in Louisville, Kentucky, U.S.A.
</item 12>

<item 13>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 13>

<item 14>
Paul Schulte
Paul Schulte OMI (1896 – 1975), was a German priest and missionary, known as the "Flying Priest", who founded MIVA ("Missionary International Vehicular
Association") to provide automobiles, boats and airplanes for the service of missions throughout the world.
</item 14>

<item 15>
Thomas Merton
Thomas Merton, O.C.S.O. (January 31, 1915 – December 10, 1968) was an American Catholic writer, theologian and mystic.

 A Trappist monk of the Abbey of Gethsemani, Kentucky, he was a poet, social activist, and student of comparative religion.

 In 1949, he was ordained to the priesthood and given the name Father Louis.
</item 15>

<item 16>
W. Somerset Maugham
William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story
writer.

 He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
</item 16>

<item 17>
H. G. Wood
Herbert George Wood (2 September 1879 – 9 March 1963), best known as H. G. Wood was a British theologian and academic.

 He was a lecturer in the New Testament from 1910 to 1940 at Woodbrooke College.

 At the University of Birmingham, he was the first Edward Cadbury Professor of Theology, holding the chair from 1940 to 1946, and was also Dean of the Faculty
of Arts from 1943 to 1946.
</item 17>

<item 18>
Thomas Merton Award
The Thomas Merton Award has been awarded since 1972 by the Thomas Merton Center for Peace and Social Justice in Pittsburgh, United States.

 It is named after Thomas Merton and is given annually to "national and international individuals struggling for justice."
</item 18>

<item 19>
Charles Leslie Wrenn
Charles Leslie Wrenn (1895–1969) was a British scholar.

 He became Rawlinson and Bosworth Professor of Anglo-Saxon at the University of Oxford in 1945, the successor in the chair of J.R.R. Tolkien, and held the
position until 1963.

 Wrenn was a Fellow of Pembroke College, Oxford.

 He was also a member of the Oxford literary discussion group known as the "Inklings", which included C. S. Lewis and Tolkien.

 Some of the work published by Wrenn includes "The English Language" (1949), "A Study of Old English Literature" (1967)"," and "An Old English Grammar," written
with Randolph Quirk (1955, rev. 1957).

 His literary interests were primarily comparative literature and later poets including T. S. Elliot.
</item 19>

<item 20>
Trio (film)
Trio (also known as W. Somerset Maugham's Trio) is a 1950 British anthology film based on three short stories by W. Somerset Maugham: "The Verger", "Mr.
Know-All" and "Sanatorium".

 Ken Annakin directed "The Verger" and "Mr. Know-All", while Harold French was responsible for "Sanatorium".
</item 20>
=== END ITEM id=1cb11e83b769ebc6 ===
