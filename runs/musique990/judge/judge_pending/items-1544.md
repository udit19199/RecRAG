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

=== ITEM id=d23d4364987b5a7c ===
Gold sentences and facts:
Sentence 0: Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable characters.
  Fact 0.0: Mickey Mouse is a funny animal cartoon character.
  Fact 0.1: Mickey Mouse is the mascot of The Walt Disney Company.
  Fact 0.2: Mickey Mouse was created by Walt Disney and Ub Iwerks at the Walt Disney Studios in 1928.
  Fact 0.3: Mickey Mouse is an anthropomorphic mouse.
  Fact 0.4: Mickey Mouse typically wears red shorts, large yellow shoes, and white gloves.
  Fact 0.5: Mickey Mouse is one of the world's most recognizable characters.
Sentence 1: Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game starring the famous cartoon character Mickey Mouse. In this game, Mickey must collect all of the letters of the alphabet for his museum by going to six different territories (including places inspired by the Yukon and the Caribbean). There are three levels of difficulty.
  Fact 1.0: Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game.
  Fact 1.1: Mickey's Safari in Letterland stars the famous cartoon character Mickey Mouse.
  Fact 1.2: In Mickey's Safari in Letterland, Mickey must collect all of the letters of the alphabet for his museum.
  Fact 1.3: In Mickey's Safari in Letterland, Mickey goes to six different territories.
  Fact 1.4: The six territories include places inspired by the Yukon and the Caribbean.
  Fact 1.5: Mickey's Safari in Letterland has three levels of difficulty.

Retrieved items:
<item 1>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 1>

<item 2>
Walt Disney World
Designed to supplement Disneyland in Anaheim, California, which had opened in 1955, the complex was developed by Walt Disney in the 1960s. ``The Florida Project
'', as it was known, was intended to present a distinct vision with its own diverse set of attractions. Walt Disney's original plans also called for the
inclusion of an`` Experimental Prototype Community of Tomorrow'' (EPCOT), a planned community intended to serve as a test bed for new city living innovations.
After extensive lobbying, the government of Florida created the Reedy Creek Improvement District, a special government district that essentially gave The Walt
Disney Company the standard powers and autonomy of an incorporated city. Walt Disney died on December 15, 1966, during construction of the complex. Without
Disney spearheading the construction, the company created a resort similar to Disneyland, abandoning experimental concepts for a planned community. Magic
Kingdom was the first theme park to open in the complex, in 1971, followed by Epcot in 1982, Disney's Hollywood Studios in 1989, and the most recent, Disney's
Animal Kingdom in 1998.
</item 2>

<item 3>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 3>

<item 4>
Phantom Blot
The Phantom Blot is a fictional character featured in various media by The Walt Disney Company. He is an enemy of Mickey Mouse. He first appeared in the "Mickey
Mouse" comic strip adventure "Mickey Mouse Outwits the Phantom Blot" by Floyd Gottfredson, which was published in the form of daily strips from May 20 to
September 9, 1939.
</item 4>

<item 5>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 5>

<item 6>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 6>

<item 7>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 7>

<item 8>
Mickey's Big Game Hunt
Mickey's Big Game Hunt is a 1928 silent short film in Larry Darmour's "Mickey McGuire" series starring a young Mickey Rooney. Directed by Albert Herman, the
two-reel short was released to theaters on December 23, 1928 by FBO.
</item 8>

<item 9>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 9>

<item 10>
Sport Goofy in Soccermania
Sport Goofy in Soccermania is an animated television special produced by Walt Disney Feature Animation for The Walt Disney Company. It originally aired May 27,
1987 on NBC. During its television debut it was preceded by a mockumentary showing past Goofy cartoons of him always getting everything wrong, and leading into
the cartoon special where the audience is finally shown a competent, athletic Goofy who is the hero.
</item 10>

<item 11>
Mickey Mouse Disco
Mickey Mouse Disco is an album released by Disneyland Records in 1979. A late entry in the genre of disco, "Mickey Mouse Disco" included disco versions of
Disney songs and Disney-fied versions of disco hits. The album was re-released on CD in 1995, and is currently available for download from iTunes. On April 13,
2019, the original LP was reissued for the annual Record Store Day.
</item 11>

<item 12>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 12>

<item 13>
BBC Television
BBC Television returned on 7 June 1946 at 15:00. Jasmine Bligh, one of the original announcers, made the first announcement, saying, 'Good afternoon everybody.
How are you? Do you remember me, Jasmine Bligh?'. The Mickey Mouse cartoon of 1939 was repeated twenty minutes later.[unreliable source?] Alexandra Palace was
the home base of the channel until the early 1950s when the majority of production moved into the newly acquired Lime Grove Studios.[original research?]
</item 13>

<item 14>
The Mickey Mouse Club
The Mickey Mouse Club is an American variety television show that aired intermittently from 1955 to 1996 and returned in 2017 to social media. Created by Walt
Disney and produced by Walt Disney Productions, the program was first televised in 1955 by ABC, featuring a regular but ever - changing cast of mostly teen
performers. ABC broadcast reruns weekday afternoons during the 1958 -- 1959 season, airing right after American Bandstand. The show was revived after its
initial 1955 -- 1959 run on ABC, first from 1977 -- 1979 for first - run syndication, again from 1989 -- 1996 as The All - New Mickey Mouse Club (also known to
fans as MMC from 1993 -- 1996) airing exclusively on cable television's The Disney Channel, then rebooted in 2017 with the moniker Club Mickey Mouse airing
exclusively on internet social media.
</item 14>

<item 15>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 15>

<item 16>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 16>

<item 17>
Mickey Mouse
Mickey first appeared in the short Plane Crazy, debuting publicly in the short film Steamboat Willie (1928), one of the first sound cartoons. He went on to
appear in over 130 films, including The Band Concert (1935), Brave Little Tailor (1938), and Fantasia (1940). Mickey appeared primarily in short films, but also
occasionally in feature - length films. Ten of Mickey's cartoons were nominated for the Academy Award for Best Animated Short Film, one of which, Lend a Paw,
won the award in 1942. In 1978, Mickey became the first cartoon character to have a star on the Hollywood Walk of Fame.
</item 17>

<item 18>
Snooper and Blabber
Snooper and Blabber is one of the sequences from "The Quick Draw McGraw Show". This show was produced by Hanna-Barbera between 1959 and 1962.
</item 18>

<item 19>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 19>

<item 20>
Mickey Kuhn
Theodore Matthew Michael Kuhn, Jr. (born September 21, 1932), known as Mickey Kuhn, is an American former child actor of the 1930s, 1940s and 1950s. He came to
prominence in 1939 playing Beau Wilkes in Gone with the Wind.
</item 20>

<item 21>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 21>

<item 22>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 22>

<item 23>
The Kingdom of the Fairies
The Kingdom of the Fairies (), initially released in the United States as Fairyland, or the Kingdom of the Fairies and in Great Britain as The Wonders of the
Deep, or Kingdom of the Fairies, is a 1903 French silent film directed by Georges Méliès.
</item 23>

<item 24>
Miss Spider's Sunny Patch Kids
Miss Spider's Sunny Patch Kids is a 2003 American-Canadian computer-animated television special from Nelvana that premiered on Treehouse TV and Nick Jr. on
March 31, 2003. It was based on David Kirk's book series of the same name and serves as the pilot to the show "Miss Spider's Sunny Patch Friends". Voices
included Brooke Shields, Rick Moranis and Tony Jay. The characters are CGI animated insects and arachnids in a relatively natural setting, but with
anthropomorphic qualities appropriate for a children's story.
</item 24>

<item 25>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 25>

<item 26>
Baby Buggy Bunny
Baby Buggy Bunny is a "Merrie Melodies" animated short directed by Chuck Jones and written by Michael Maltese, released in 1954. The story is about a dwarf
gangster named "Babyface" Finster (based on gangster Baby Face Nelson) who, after a clever bank robbery, loses his ill-gotten gains down Bugs Bunny's rabbit
hole, forcing him to don the disguise of an orphan baby to get it back.
</item 26>

<item 27>
The Night Before Christmas (1933 film)
The Night Before Christmas, also known as Santa's Toys, is a 1933 American Pre-Code animated short film produced by Walt Disney Productions and released by
United Artists. Part of the "Silly Symphony" series, the film is an adaptation of Clement Clarke Moore's poem "A Visit from St. Nicholas", popularly called "The
Night Before Christmas". The film was directed by Disney animator Wilfred Jackson.
</item 27>

<item 28>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' 32nd animated feature film The Lion King (1994). The character is voiced by Jeremy Irons
while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice.
Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in both of which he is voiced entirely by
Cummings, as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John Vickery.
</item 28>

<item 29>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 29>

<item 30>
Allison Fonte
After her stint with "the New Mickey Mouse Club", Allison attended Stanford University and was a founding partner in a creative firm in New York City called
Pompei A.D. She spun off part of that company into Allison Fonte Public Relations, also in New York. Allison attended the New Mouseketeers' reunion in May 2001,
along with eight other 1970s Mouseketeers.
</item 30>

<item 31>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 31>

<item 32>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 32>

<item 33>
Mr. Lawrence
Douglas Lawrence Osowski, credited as Mr. Lawrence and sometimes Doug Lawrence, is an American voice actor, writer, director, comedian, and storyboard artist.
He is known for his work as a writer and actor for the animated series Rocko's Modern Life and SpongeBob SquarePants.
</item 33>

<item 34>
Copyright Term Extension Act
Since 1990, The Walt Disney Company had lobbied for copyright extension. The legalisation delayed the entry into the public domain of the earliest Mickey Mouse
movies, leading detractors to the nickname ``The Mickey Mouse Protection Act ''.
</item 34>

<item 35>
The Proud Family
"The Proud Family" was created by Walt Disney Animation Studios animator Bruce W. Smith and was produced by Jambalaya Studios. Originally piloted for Disney's
One Saturday Morning, then Nickelodeon, it was eventually picked up by Disney Channel and started airing in September 2001. An original pilot was made and
produced by Nickelodeon in 1999 but was never shown to the public resulting in Nickelodeon passing the show on. Many of the later episodes of "The Proud Family"
were produced using Adobe Flash.
</item 35>

<item 36>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994). The character is voiced by Jeremy Irons while his
singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his singing voice. Subsequently,
Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced entirely by Cummings, and has a non
speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role of Scar was originated by John
Vickery.
</item 36>

<item 37>
Ted Key
Ted Key (born Theodore Keyser; August 25, 1912 – May 3, 2008), was an American cartoonist and writer. He is best known as the creator of the cartoon panel
"Hazel", which was later the basis for a television series of the same name, and also the creator of "Peabody's Improbable History".
</item 37>

<item 38>
Mickey's Safari in Letterland
Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game starring the famous cartoon character Mickey Mouse. In this game,
Mickey must collect all of the letters of the alphabet for his museum by going to six different territories (including places inspired by the Yukon and the
Caribbean). There are three levels of difficulty.
</item 38>

<item 39>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 39>

<item 40>
Mickey Mouse
Mickey generally appears alongside his girlfriend Minnie Mouse, his pet dog Pluto, his friends Donald Duck and Goofy, and his nemesis Pete, among others (see
Mickey Mouse universe). Though originally characterized as a cheeky lovable rogue, Mickey was rebranded over time as a nice guy, usually seen as an honest and
bodacious hero. In 2009, Disney began to rebrand the character again by putting less emphasis on his friendly, well-meaning persona and reintroducing the more
menacing and stubborn sides of his personality, beginning with the video game "Epic Mickey".
</item 40>

<item 41>
Cody Martin
Cody Martin (played by Cole Sprouse) is a main character created by Danny Kallis and Jim Geoghan for "The Suite Life of Zack & Cody" and its sequel/spin-off
"The Suite Life on Deck". Cody also appeared on cross-over episodes of other Disney Channel series, such as "That's So Raven", "Wizards of Waverly Place",
"Hannah Montana", "I'm in the Band", "So Random!" and the special, "".
</item 41>

<item 42>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 42>

<item 43>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 43>

<item 44>
Scar (The Lion King)
Scar is a fictional character who appears in Walt Disney Pictures' animated feature film The Lion King (1994) as the main antagonist. The character is voiced by
Jeremy Irons while his singing voice is provided by both Irons and Jim Cummings, the latter of whom was hired to replace Irons when the former damaged his
singing voice. Subsequently, Scar makes minor appearances in The Lion King II: Simba's Pride (1998) and The Lion King 11⁄2 (2004), in which he is voiced
entirely by Cummings, and has a non speaking role in The Lion King 11⁄2 as well as appearing in the Broadway musical adaptation of the film, in which the role
of Scar was originated by John Vickery.
</item 44>

<item 45>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 45>

<item 46>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 46>

<item 47>
The Pointer
The cartoon follows Mickey Mouse as he tries to teach his dog Pluto to be a pointer dog during a quail hunt. It was directed by Clyde Geronimi and features the
voices of Walt Disney as Mickey and Lee Millar as Pluto.
</item 47>

<item 48>
Mickey's Revue
Mickey's Revue is a 1932 Walt Disney cartoon, directed by Wilfred Jackson, which features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow
performing a song and dance show.
</item 48>

<item 49>
The Land of Stories
The Land of Stories is a series of children's fiction, adventure and fantasy books written by American author, actor and singer Chris Colfer. The first book,
The Wishing Spell, was released on July 17, 2012. The sixth and final book was published in July 2017. The books are described by Colfer as a ``modern day fairy
tale '', following twins Alex and Conner Bailey as they fall from the real world into a world full of fairy tales they have only ever read about before and
discover there is more to this world than meets the eye.
</item 49>

<item 50>
Derek Drymon
Derek Drymon (born November 19, 1968) is an American writer, storyboard artist, television director, executive producer, and supervising producer. He has worked
on numerous animated cartoon productions of the 1990s and 2000s, best known for his work on "Rocko's Modern Life", "SpongeBob SquarePants" and "Adventure Time".
</item 50>
=== END ITEM id=d23d4364987b5a7c ===

=== ITEM id=1c70c847c39f5bcc ===
Gold sentences and facts:
Sentence 0: The Sepon mine is one of the largest gold mines in Laos and in the world. The mine is located in the south of the country in Savannakhet Province. The mine has estimated reserves of 7.65 million oz of gold.
  Fact 0.0: The Sepon mine is one of the largest gold mines in Laos.
  Fact 0.1: The Sepon mine is one of the largest gold mines in the world.
  Fact 0.2: The Sepon mine is located in the south of Laos.
  Fact 0.3: The Sepon mine is located in Savannakhet Province.
  Fact 0.4: The Sepon mine has estimated reserves of 7.65 million oz of gold.
Sentence 1: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 1.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 1.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 1.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 1.3: Myanmar lies to the southeast of the Himalayas.
  Fact 1.4: To the west of Myanmar is the Bay of Bengal.
  Fact 1.5: To the south of Myanmar is the Andaman Sea.
  Fact 1.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 2: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 2.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 2.1: The dynasty regrouped and defeated Siam in 1614.
  Fact 2.2: The dynasty restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 2.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 2.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 2.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 2.6: Its trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 2.7: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 2.8: From the 1720s onward, the kingdom had a nagging rebellion in Lan Na.
  Fact 2.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 2.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 2.11: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 3: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 3.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 3.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 3.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 3.3: The Ottoman-Portuguese naval wars in the Indian Ocean took place throughout the 16th century.
  Fact 3.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 3.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 3.6: The new coinage of the Ajuran Empire followed the Ottoman pattern.
  Fact 3.7: The new coinage proclaimed an attitude of economic independence in regard to the Portuguese.

Retrieved items:
<item 1>
Nong Nam Sai, Sikhio
Nong Nam Sai (หนองน้ำใส) is a sub-district, ("Tambon"), in the Sikhio District of Nakhon Ratchasima Province, Thailand. It was created in 1996, and covers
101 km², 18 villages, and 12,443 citizens.
</item 1>

<item 2>
Kendawangan mine
The Kendawangan mine is a large mine located in Indonesia in the province of West Kalimantan. Kendawangan represents one of the largest bauxite reserve in
Indonesia and one of the largest in Asia, having estimated reserves of 42 million tonnes.
</item 2>

<item 3>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 3>

<item 4>
Battle of Palembang
The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch
Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on
Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential
as a military base to both the Allies and the Japanese.
</item 4>

<item 5>
Indian National Army
Under Bose's leadership, the INA drew ex-prisoners and thousands of civilian volunteers from the Indian expatriate population in Malaya (present - day Malaysia)
and Burma. This second INA fought along with the Imperial Japanese Army against the British and Commonwealth forces in the campaigns in Burma, in Imphal and at
Kohima, and later against the successful Burma Campaign of the Allies.
</item 5>

<item 6>
Sino-Tibetan relations during the Ming dynasty
Shih-Shan Henry Tsai writes that the Yongle Emperor sent his eunuch Yang Sanbao into Tibet in 1413 to gain the allegiance of various Tibetan princes, while the
Yongle Emperor paid a small fortune in return gifts for tributes in order to maintain the loyalty of neighboring vassal states such as Nepal and Tibet. However,
Van Praag states that Tibetan rulers upheld their own separate relations with the kingdoms of Nepal and Kashmir, and at times "engaged in armed confrontation
with them."
</item 6>

<item 7>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 7>

<item 8>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 8>

<item 9>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 9>

<item 10>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 10>

<item 11>
Myanmar
The Rohingya people have consistently faced human rights abuses by the Burmese regime that has refused to acknowledge them as Burmese citizens (despite some of
them having lived in Burma for over three generations)—the Rohingya have been denied Burmese citizenship since the enactment of a 1982 citizenship law. The law
created three categories of citizenship: citizenship, associate citizenship, and naturalised citizenship. Citizenship is given to those who belong to one of the
national races such as Kachin, Kayah (Karenni), Karen, Chin, Burman, Mon, Rakhine, Shan, Kaman, or Zerbadee. Associate citizenship is given to those who cannot
prove their ancestors settled in Myanmar before 1823, but can prove they have one grandparent, or pre-1823 ancestor, who was a citizen of another country, as
well as people who applied for citizenship in 1948 and qualified then by those laws. Naturalized citizenship is only given to those who have at least one parent
with one of these types of Burmese citizenship or can provide "conclusive evidence" that their parents entered and resided in Burma prior to independence in
1948.
</item 11>

<item 12>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 12>

<item 13>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 13>

<item 14>
Indian Rebellion of 1857
The rebellion began on 10 May 1857 in the form of a mutiny of sepoys of the Company's army in the garrison town of Meerut, 40 miles northeast of Delhi (now Old
Delhi). It then erupted into other mutinies and civilian rebellions, chiefly in the upper Gangetic plain and central India, though incidents of revolt also
occurred farther north and east. The rebellion posed a considerable threat to British power in that region, and was contained only with the rebels' defeat in
Gwalior on 20 June 1858. On 1 November 1858, the British granted amnesty to all rebels not involved in murder, though they did not declare the hostilities
formally to have ended until 8 July 1859.
</item 14>

<item 15>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 15>

<item 16>
Sepon mine
The Sepon mine is one of the largest gold mines in Laos and in the world. The mine is located in the south of the country in Savannakhet Province. The mine has
estimated reserves of 7.65 million oz of gold.
</item 16>

<item 17>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 17>

<item 18>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 18>

<item 19>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 19>

<item 20>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 20>

<item 21>
Mali
Although Mali has enjoyed a reasonably good inter-ethnic relationships based on the long history of coexistence, some hereditary servitude and bondage
relationship exist, as well as ethnic tension between settled Songhai and nomadic Tuaregs of the north. Due to a backlash against the northern population after
independence, Mali is now in a situation where both groups complain about discrimination on the part of the other group. This conflict also plays a role in the
continuing Northern Mali conflict where there is a tension between both Tuaregs and the Malian government, and the Tuaregs and radical Islamists who are trying
to establish sharia law.
</item 21>

<item 22>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 22>

<item 23>
Grand Palace
The Grand Palace (, ) is a complex of buildings at the heart of Bangkok, Thailand. The palace has been the official residence of the Kings of Siam (and later
Thailand) since 1782. The king, his court, and his royal government were based on the grounds of the palace until 1925. King Bhumibol Adulyadej (Rama IX),
resided at the Chitralada Royal Villa and his successor King Vajiralongkorn (Rama X) at the Amphorn Sathan Residential Hall, both in the Dusit Palace, but the
Grand Palace is still used for official events. Several royal ceremonies and state functions are held within the walls of the palace every year. The palace is
one of the most popular tourist attractions in Thailand.
</item 23>

<item 24>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 24>

<item 25>
Siddhi Savetsila
Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal
grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V
(Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a
direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
</item 25>

<item 26>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 26>

<item 27>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 27>

<item 28>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 28>

<item 29>
Myanmar
Myanmar (myan-MAR i/miɑːnˈmɑːr/ mee-ahn-MAR, /miˈɛnmɑːr/ mee-EN-mar or /maɪˈænmɑːr/ my-AN-mar (also with the stress on first syllable); Burmese pronunciation:
[mjəmà]),[nb 1] officially the Republic of the Union of Myanmar and also known as Burma, is a sovereign state in Southeast Asia bordered by Bangladesh, India,
China, Laos and Thailand. One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the
Andaman Sea. The country's 2014 census revealed a much lower population than expected, with 51 million people recorded. Myanmar is 676,578 square kilometres
(261,227 sq mi) in size. Its capital city is Naypyidaw and its largest city is Yangon (Rangoon).
</item 29>

<item 30>
Trowulan
Trowulan is an archaeological site in Trowulan Subdistrict, Mojokerto Regency, in the Indonesian province of East Java. It includes approximately 100 square
kilometres and has been theorized to be the site of the eponymous capital city of the Majapahit Empire, which is described by Mpu Prapanca in the 14th-century
poem Nagarakretagama and in a 15th-century Chinese source. When it was the capital of the Majapahit Empire, the city was known as Wilwatikta, which is a name
also synonymous with the empire's name. It was razed during the invasion of Girindrawardhana to defeat Kertabhumi in 1478. After this event Majapahit's capital
was moved to Daha (Kediri). The Trowulan Museum includes a collection of artifacts.
</item 30>

<item 31>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 31>

<item 32>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 32>

<item 33>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 33>

<item 34>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 34>

<item 35>
Africa
In the late 19th century, the European imperial powers engaged in a major territorial scramble and occupied most of the continent, creating many colonial
territories, and leaving only two fully independent states: Ethiopia (known to Europeans as ``Abyssinia ''), and Liberia. Egypt and Sudan were never formally
incorporated into any European colonial empire; however, after the British occupation of 1882, Egypt was effectively under British administration until 1922.
</item 35>

<item 36>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 36>

<item 37>
History of South Sudan
The lack of formal authority was filled in the 1850s by a set of powerful merchant princes. In the east Muhammad Ahmad al-Aqqad controlled much land, but the
most powerful was Al-Zubayr Rahma Mansur who came to control the Bahr el Ghazal and other parts of South Sudan. Al-Zubayr was a merchant from Khartoum, who
hired his own private army and marched south.
</item 37>

<item 38>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 38>

<item 39>
Patani United Liberation Organisation
The Patani United Liberation Organisation (Malay: Pertubuhan Pembebasan Bersatu Patani; abbreviated PULO) is a separatist insurgent group in Thailand, calling
for an independent Patani. The PULO, along with others, is currently fighting for the independence of Thailand's predominantly Malay Muslim south.
</item 39>

<item 40>
Partition of the Ottoman Empire
On the Arabian Peninsula, the Arabs were able to establish a number of independent states. In 1916 Hussein bin Ali, Sharif of Mecca, established the Kingdom of
Hejaz, while the Emirate of Riyadh was transformed into the Sultanate of Nejd. In 1926 the Kingdom of Nejd and Hejaz was formed, which in 1932 became the
kingdom of Saudi Arabia. The Mutawakkilite Kingdom of Yemen became independent in 1918, while the Arab States of the Persian Gulf became de facto British
protectorates, with some internal autonomy.
</item 40>

<item 41>
Mexican War of Independence
On September 27, 1821 the Army of the Three Guarantees entered Mexico City, and the following day Iturbide proclaimed the independence of the Mexican Empire, as
New Spain was henceforth to be called. The Treaty of Córdoba was not ratified by the Spanish Cortes. Iturbide included a special clause in the treaty that left
open the possibility for a criollo monarch to be appointed by a Mexican congress if no suitable member of the European royalty would accept the Mexican crown.
Half of the new government employees appointed were Iturbide's followers.
</item 41>

<item 42>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 42>

<item 43>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 43>

<item 44>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 44>

<item 45>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 45>

<item 46>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 46>

<item 47>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 47>

<item 48>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 48>

<item 49>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 49>

<item 50>
Indian Rebellion of 1857
Almost from the moment the first sepoys mutinied in Meerut, the nature and the scope of the Indian Rebellion of 1857 has been contested and argued over.
Speaking in the House of Commons in July 1857, Benjamin Disraeli labelled it a 'national revolt' while Lord Palmerston, the Prime Minister, tried to downplay
the scope and the significance of the event as a 'mere military mutiny'. Reflecting this debate, an early historian of the rebellion, Charles Ball, used the
word mutiny in his title, but labelled it a 'struggle for liberty and independence as a people' in the text. Historians remain divided on whether the rebellion
can properly be considered a war of Indian independence or not, although it is popularly considered to be one in India. Arguments against include:
</item 50>
=== END ITEM id=1c70c847c39f5bcc ===
