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

=== ITEM id=0a69bbe17f1fb3a0 ===
Gold sentences and facts:
Sentence 0: Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie. This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
  Fact 0.0: Universal owned the rights to the "Oswald the Lucky Rabbit" character.
  Fact 0.1: Walt Disney and Ub Iwerks had created Oswald the Lucky Rabbit.
  Fact 0.2: Disney and Iwerks' Oswald films had enjoyed a successful theatrical run.
  Fact 0.3: Charles Mintz unsuccessfully demanded that Disney accept a lower fee for producing the Oswald property.
  Fact 0.4: Mintz produced the Oswald films with his own group of animators.
  Fact 0.5: Disney and Iwerks created Mickey Mouse.
  Fact 0.6: Mickey Mouse starred in 1928 in the first "sync" sound animated short, Steamboat Willie.
  Fact 0.7: Steamboat Willie effectively launched Walt Disney Studios' foothold.
  Fact 0.8: Universal became a minor player in film animation.
  Fact 0.9: Universal severed its link to Mintz.
  Fact 0.10: Universal formed its own in-house animation studio to produce Oswald cartoons.
  Fact 0.11: Universal's in-house animation studio was headed by Walter Lantz.
Sentence 1: The Mickey Mouse Club is an American variety television show that aired intermittently from 1955 to 1996 and returned in 2017 to social media. Created by Walt Disney and produced by Walt Disney Productions, the program was first televised in 1955 by ABC, featuring a regular but ever - changing cast of mostly teen performers. ABC broadcast reruns weekday afternoons during the 1958 -- 1959 season, airing right after American Bandstand. The show was revived after its initial 1955 -- 1959 run on ABC, first from 1977 -- 1979 for first - run syndication, again from 1989 -- 1996 as The All - New Mickey Mouse Club (also known to fans as MMC from 1993 -- 1996) airing exclusively on cable television's The Disney Channel, then rebooted in 2017 with the moniker Club Mickey Mouse airing exclusively on internet social media.
  Fact 1.0: The Mickey Mouse Club is an American variety television show.
  Fact 1.1: The Mickey Mouse Club aired intermittently from 1955 to 1996.
  Fact 1.2: The Mickey Mouse Club returned in 2017 to social media.
  Fact 1.3: The Mickey Mouse Club was created by Walt Disney and produced by Walt Disney Productions.
  Fact 1.4: The Mickey Mouse Club was first televised in 1955 by ABC.
  Fact 1.5: The Mickey Mouse Club featured a regular but ever-changing cast of mostly teen performers.
  Fact 1.6: ABC broadcast reruns of The Mickey Mouse Club on weekday afternoons during the 1958-1959 season.
  Fact 1.7: The ABC reruns aired right after American Bandstand.
  Fact 1.8: The Mickey Mouse Club was revived for first-run syndication from 1977 to 1979.
  Fact 1.9: The Mickey Mouse Club was revived again from 1989 to 1996 as The All-New Mickey Mouse Club, also known to fans as MMC from 1993 to 1996.
  Fact 1.10: The All-New Mickey Mouse Club aired exclusively on cable television's The Disney Channel.
  Fact 1.11: The Mickey Mouse Club was rebooted in 2017 with the moniker Club Mickey Mouse.
  Fact 1.12: Club Mickey Mouse airs exclusively on internet social media.

Retrieved items:
<item 1>
Monsterpiece Theater
While using Muppet characters to act out educational principles, primarily Grover and other Muppet monsters, "Monsterpiece Theater" is also a parody of the
similarly acclaimed PBS show "Masterpiece Theatre", now known simply as "Masterpiece". The theme song is also a modified version of "Fanfare-Rondeau", the
"Masterpiece" theme song, only with trumpets and a much more upbeat tempo.
</item 1>

<item 2>
BBC Television
BBC Television returned on 7 June 1946 at 15:00. Jasmine Bligh, one of the original announcers, made the first announcement, saying, 'Good afternoon everybody.
How are you? Do you remember me, Jasmine Bligh?'. The Mickey Mouse cartoon of 1939 was repeated twenty minutes later.[unreliable source?] Alexandra Palace was
the home base of the channel until the early 1950s when the majority of production moved into the newly acquired Lime Grove Studios.[original research?]
</item 2>

<item 3>
This Is Your Life
This Is Your Life was an American reality documentary series broadcast on NBC radio from 1948 to 1952, and on NBC television from 1952 to 1961. It was
originally hosted by its creator and producer Ralph Edwards. In the program, the host would surprise guests and then take them through a retrospective of their
lives in front of an audience, including appearances by colleagues, friends, and family. Edwards revived the show in 1971 -- 1972, and Joseph Campanella hosted
a version in 1983. Edwards returned for some specials in the late 1980s, before his death in 2005.
</item 3>

<item 4>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired
from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his various friends
in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr. Lawrence, Jill
Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway voicing the
superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 4>

<item 5>
Zorro and Son
Zorro and Son is an American television Western based on the character Zorro that aired on CBS. Created by Walt Disney Television, the series stars Henry Darrow
as Zorro (Don Diego) and Paul Regina as his son Zorro Jr. (Don Carlos).
</item 5>

<item 6>
Baby Buggy Bunny
Baby Buggy Bunny is a "Merrie Melodies" animated short directed by Chuck Jones and written by Michael Maltese, released in 1954. The story is about a dwarf
gangster named "Babyface" Finster (based on gangster Baby Face Nelson) who, after a clever bank robbery, loses his ill-gotten gains down Bugs Bunny's rabbit
hole, forcing him to don the disguise of an orphan baby to get it back.
</item 6>

<item 7>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 7>

<item 8>
Mickey's Revue
Mickey's Revue is a 1932 Walt Disney cartoon, directed by Wilfred Jackson, which features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow
performing a song and dance show.
</item 8>

<item 9>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 9>

<item 10>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 10>

<item 11>
Diane Disney Miller
Diane Marie Disney-Miller (December 18, 1933 – November 19, 2013) was the only biological child of Walt Disney and his wife Lillian Bounds Disney. Diane
co-founded the Walt Disney Family Museum alongside her family. She was president of the Board of Directors of the Walt Disney Family Foundation. The museum,
which opened in 2009, was established to promote and inspire creativity and innovation and celebrate and study the life of Walt Disney.
</item 11>

<item 12>
Disney Parks, Experiences and Products
Disney Parks, Experiences and Products, Inc., formerly Walt Disney Parks and Resorts Worldwide, Inc. and informally known as Disney Parks, is one of The Walt
Disney Company's four major business segments and a subsidiary. It was founded in 1971, following the opening of Magic Kingdom at Walt Disney World Resort in
Bay Lake, Florida just outside of Orlando, Florida.
</item 12>

<item 13>
High Feather
High Feather is a 10-episode educational television show which ran on PBS in the 1980s; each episode was 30 minutes long. The program's name came from the Old
English expression "High Fettle", meaning enjoying life and cheerfully doing the tasks of living. The heartfelt spirit of the show was captured in the lyrics to
its theme song: "I'm in High Feather. Feel like the sun is shining on me. High Feather. I'm as free as I can be..."
</item 13>

<item 14>
Walt Disney World
The Walt Disney World Resort, commonly known as Walt Disney World, or often just as Disney World, is an entertainment complex in Bay Lake and Lake Buena Vista,
Florida, near Orlando and Kissimmee, Florida. Opened on October 1, 1971, the resort is owned and operated by Walt Disney Parks, Experiences and Consumer
Products, a division of The Walt Disney Company. It was initially operated by Walt Disney World Company. The property covers 27,258 acres (43 sq mi; 110 km),
featuring four theme parks, two water parks, twenty - seven themed resort hotels, nine non-Disney hotels, several golf courses, a camping resort, and other
entertainment venues, including the outdoor shopping center Disney Springs.
</item 14>

<item 15>
The Gospel Bill Show
The Gospel Bill Show is a Christian-values based television show that was produced by Willie George Ministries from June 4, 1981 to May 12, 1993. (Later
episodes were titled as Adventures in Dry Gulch but featured the same characters and premise.)
</item 15>

<item 16>
Winnie-the-Pooh
On 19 February 2007 Disney lost a court case in Los Angeles which ruled their ``misguided claims ''to dispute the licensing agreements with Slesinger, Inc. were
unjustified, but a federal ruling of 28 September 2009, again from Judge Florence - Marie Cooper, determined that the Slesinger family had granted all trademark
and copyright rights to Disney, although Disney must pay royalties for all future use of the characters. Both parties have expressed satisfaction with the
outcome.
</item 16>

<item 17>
The Kingdom of the Fairies
The Kingdom of the Fairies (), initially released in the United States as Fairyland, or the Kingdom of the Fairies and in Great Britain as The Wonders of the
Deep, or Kingdom of the Fairies, is a 1903 French silent film directed by Georges Méliès.
</item 17>

<item 18>
Derek Drymon
Derek Drymon (born November 19, 1968) is an American writer, storyboard artist, television director, executive producer, and supervising producer. He has worked
on numerous animated cartoon productions of the 1990s and 2000s, best known for his work on "Rocko's Modern Life", "SpongeBob SquarePants" and "Adventure Time".
</item 18>

<item 19>
Poor Unfortunate Souls
``Poor Unfortunate Souls ''is a song from the Walt Disney Pictures animated film The Little Mermaid. Written by Howard Ashman and Alan Menken and performed by
Pat Carroll,`` Poor Unfortunate Souls'' is sung to Princess Ariel by Ursula the Sea Witch. In a style that combines Broadway theatre with Burlesque, Ursula uses
the song to seduce Ariel into trading her voice for the chance to temporarily become human.
</item 19>

<item 20>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 20>

<item 21>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 21>

<item 22>
The Poor Boob
The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film
stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount
Pictures.
</item 22>

<item 23>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 23>

<item 24>
BBC Television
On 1 September 1939, two days before Britain declared war on Germany, the station was taken off air with little warning; the government was concerned that the
VHF transmissions would act as a beacon to enemy aircraft homing in on London. Also, many of the television service's technical staff and engineers would be
needed for the war effort, in particular on the radar programme. The last programme transmitted was a Mickey Mouse cartoon, Mickey's Gala Premier (1933), which
was followed by test transmissions; this account refuted the popular memory according to which broadcasting was suspended before the end of the cartoon.
</item 24>

<item 25>
Wednesday Addams
In Addams' cartoons, which first appeared in The New Yorker, Wednesday and other members of the family had no names. When the characters were adapted to the
1964 television series, Charles Addams gave her the name ``Wednesday '', based on the well - known nursery rhyme line,`` Wednesday's child is full of woe''. She
is the sister of Pugsley Addams (and, in the movie Addams Family Values, also the sister of Pubert Addams), and she is the only daughter of Gomez and Morticia
Addams.
</item 25>

<item 26>
Copyright Term Extension Act
Since 1990, The Walt Disney Company had lobbied for copyright extension. The legalisation delayed the entry into the public domain of the earliest Mickey Mouse
movies, leading detractors to the nickname ``The Mickey Mouse Protection Act ''.
</item 26>

<item 27>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 27>

<item 28>
Buzz Lightyear
Tim Allen voiced the character in the Toy Story film series and the Buzz Lightyear movie, while Patrick Warburton provided Buzz's voice for the TV series, and
Pat Fraley voiced him for the video games and the attractions in Disney Parks.
</item 28>

<item 29>
The Swift Show
The Swift Show is an American variety/game show that aired on Thursdays at 8:30pm EST on NBC premiering April 1, 1948 and running to 1949.
</item 29>

<item 30>
Theater Television Network
The Theater Television Network was an early American television network founded in 1951. The network was not a traditional 1950s television network: unlike the
other TV networks that operated at that time, Theater Network programs were not broadcast into homes; instead, they aired at participating movie theaters.
</item 30>

<item 31>
The Cube (film)
The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and
directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before
focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
</item 31>

<item 32>
Phantom Blot
The Phantom Blot is a fictional character featured in various media by The Walt Disney Company. He is an enemy of Mickey Mouse. He first appeared in the "Mickey
Mouse" comic strip adventure "Mickey Mouse Outwits the Phantom Blot" by Floyd Gottfredson, which was published in the form of daily strips from May 20 to
September 9, 1939.
</item 32>

<item 33>
The Dukes of Hazzard
The Dukes of Hazzard Genre Action / Adventure Family Comedy - drama Created by Gy Waldron and Jerry Rushing Starring Tom Wopat John Schneider Catherine Bach
Denver Pyle Rick Hurst Sonny Shroyer Ben Jones James Best Sorrell Booke Waylon Jennings Byron Cherry Christopher Mayer Narrated by Waylon Jennings Opening theme
``Good Ol 'Boys ''performed by Waylon Jennings Country of origin United States Original language (s) English No. of seasons 7 No. of episodes 147 (list of
episodes) Production Camera setup Single - camera Running time 45 -- 49 minutes Production company (s) Paul R. Picard Productions and Piggy Productions, Inc.
(season 1) Lou Step Productions (seasons 2 -- 7) Warner Bros. Television Distributor Warner Bros. Television Distribution Release Original network CBS Audio
format Mono Original release January 26, 1979 (1979 - 01 - 26) -- February 8, 1985 (1985 - 02 - 08) Chronology Followed by The Dukes The Dukes of Hazzard:
Reunion!
</item 33>

<item 34>
Santa Claus Is Comin' to Town (film)
Santa Claus Is Comin 'to Town is a 1970 Christmas stop motion animated television special produced by Rankin / Bass Productions. The film stars Fred Astaire as
the narrator S.D. Kluger, Mickey Rooney as Kris Kringle / Santa Claus, Keenan Wynn as the Winter Warlock, and Paul Frees in various roles. The film tells the
story of how Santa Claus and several Claus - related Christmas traditions came to be. It is based on the hit Christmas song Santa Claus Is Comin' to Town, which
was introduced on radio by Eddie Cantor in 1934, and the story of Saint Nicholas.
</item 34>

<item 35>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 35>

<item 36>
American Bandstand
"American Bandstand" premiered locally in late March 1950 as Bandstand on Philadelphia television station WFIL-TV Channel 6 (now WPVI-TV), as a replacement for
a weekday movie that had shown predominantly British films. Hosted by Bob Horn as a television adjunct to his radio show of the same name on WFIL radio,
"Bandstand" mainly featured short musical films produced by Snader Telescriptions and Official Films, with occasional studio guests. This incarnation was an
early predecessor of sorts of the music video shows that became popular in the 1980s, featuring films that are themselves the ancestors of music videos.
</item 36>

<item 37>
The Funny Side
The Funny Side is an American sketch comedy program that aired on NBC as part of its 1971 fall lineup.
</item 37>

<item 38>
The Dukes of Hazzard
The Dukes of Hazzard is an American action - comedy television series that aired on CBS from January 26, 1979, to February 8, 1985. The show aired for a total
of 147 episodes spanning seven seasons. The series was inspired by the 1975 film Moonrunners, which was also created by Gy Waldron and had many identical or
similar character names and concepts.
</item 38>

<item 39>
List of Disney's Beauty and the Beast characters
The Featherduster is a maid of the castle, who is also Lumière's girlfriend. She is transformed into a feather duster as a cause of the Enchantress' spell. She
appears in Beauty and the Beast and Belle's Magical World. She also makes a cameo in Beauty and the Beast: The Enchanted Christmas. There have been some changes
to her name throughout the different shows produced; in the musical, she is called Babette; and in Belle's Magical World, she is called Fifi. In the 2017 live -
action film, she is portrayed by Gugu Mbatha - Raw and is called Plumette and was transformed into a swan - shaped feather duster.
</item 39>

<item 40>
The Mickey Mouse Club
The Mickey Mouse Club is an American variety television show that aired intermittently from 1955 to 1996 and returned in 2017 to social media. Created by Walt
Disney and produced by Walt Disney Productions, the program was first televised in 1955 by ABC, featuring a regular but ever - changing cast of mostly teen
performers. ABC broadcast reruns weekday afternoons during the 1958 -- 1959 season, airing right after American Bandstand. The show was revived after its
initial 1955 -- 1959 run on ABC, first from 1977 -- 1979 for first - run syndication, again from 1989 -- 1996 as The All - New Mickey Mouse Club (also known to
fans as MMC from 1993 -- 1996) airing exclusively on cable television's The Disney Channel, then rebooted in 2017 with the moniker Club Mickey Mouse airing
exclusively on internet social media.
</item 40>

<item 41>
Fol-de-Rol
Fol-de-Rol is a prime-time family variety special in the USA that was set at a medieval fair, produced by Sid and Marty Krofft and based on their 1968 live
puppet show. It was broadcast by ABC on February 27, 1972. It was directed by Tony Charmoli and scripted by David Robison, Les Pine, Jerry Mayer and Dennis
Kleinhole.
</item 41>

<item 42>
The Pointer
The cartoon follows Mickey Mouse as he tries to teach his dog Pluto to be a pointer dog during a quail hunt. It was directed by Clyde Geronimi and features the
voices of Walt Disney as Mickey and Lee Millar as Pluto.
</item 42>

<item 43>
Cammie King
Eleanore Cammack ``Cammie ''King (August 5, 1934 -- September 1, 2010) was an American child actress. She is best known for her portrayal of`` Bonnie Blue
Butler'' in Gone with the Wind (1939). She also provided the voice for the doe ``Faline ''as a fawn in the animated Disney film, Bambi (1942).
</item 43>

<item 44>
The Proud Family
"The Proud Family" was created by Walt Disney Animation Studios animator Bruce W. Smith and was produced by Jambalaya Studios. Originally piloted for Disney's
One Saturday Morning, then Nickelodeon, it was eventually picked up by Disney Channel and started airing in September 2001. An original pilot was made and
produced by Nickelodeon in 1999 but was never shown to the public resulting in Nickelodeon passing the show on. Many of the later episodes of "The Proud Family"
were produced using Adobe Flash.
</item 44>

<item 45>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 45>

<item 46>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory is a 1971 American musical fantasy family film directed by Mel Stuart, and starring Gene Wilder as Willy Wonka. It is an
adaptation of the 1964 novel Charlie and the Chocolate Factory by Roald Dahl. Dahl was credited with writing the film's screenplay; however, David Seltzer, who
went uncredited in the film, was brought in to re-work the screenplay against Dahl's wishes, making major changes to the ending and adding musical numbers.
These changes and other decisions made by the director led Dahl to disown the film.
</item 46>

<item 47>
Marvel Comics
Walt Disney Parks and Resorts plans on creating original Marvel attractions at their theme parks, with Hong Kong Disneyland becoming the first Disney theme park
to feature a Marvel attraction. Due to the licensing agreement with Universal Studios, signed prior to Disney's purchase of Marvel, Walt Disney World and Tokyo
Disney are barred from having Marvel characters in their parks. However, this only includes characters Universal is currently using, other characters in their
"families" (X-Men, Avengers, Fantastic Four, etc.), and the villains associated with said characters. This clause has allowed Walt Disney World to have meet and
greets, merchandise, attractions and more with other Marvel characters not associated with the characters at Islands of Adventures, such as Star-Lord and Gamora
from Guardians of the Galaxy as well as Baymax and Hiro from Big Hero 6.
</item 47>

<item 48>
Once Upon a Time in Wonderland
Once Upon a Time in Wonderland is an American fantasy - drama series that aired on ABC from October 10, 2013 to April 3, 2014. It was created by Edward Kitsis,
Adam Horowitz, Zack Estrin, and Jane Espenson for ABC Studios. The program is a spin - off of the prior ABC series Once Upon a Time and aired on ABC at 8: 00 pm
Eastern / 7: 00 pm Central on Thursday nights in the 2013 -- 14 television season beginning October 10, 2013.
</item 48>

<item 49>
Ernest P. Worrell
Ernest P. Worrell is a fictional character portrayed by American actor Jim Varney in a series of television commercials, primarily shot on digital video (a
novelty at the time), and later in a television series (Hey Vern, It's Ernest!) as well as a series of feature films. Ernest was created by the Nashville
advertising agency Carden & Cherry and was used in various local television ad campaigns. The only national products he promoted were The Coca - Cola Company's
sodas, Chex, and Taco John's. The first Ernest commercial, filmed in 1980, advertised an appearance by the Dallas Cowboys Cheerleaders at Beech Bend Park, an
amusement park near Bowling Green, Kentucky. The format of the commercials seldom varied.
</item 49>

<item 50>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired on
Nickelodeon from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his
various friends in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr.
Lawrence, Jill Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway
voicing the superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 50>

<item 51>
Ted Key
Ted Key (born Theodore Keyser; August 25, 1912 – May 3, 2008), was an American cartoonist and writer. He is best known as the creator of the cartoon panel
"Hazel", which was later the basis for a television series of the same name, and also the creator of "Peabody's Improbable History".
</item 51>

<item 52>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 52>

<item 53>
The Dinosaurs!
The Dinosaurs!, American television miniseries produced by WHYY-TV for PBS in 1992, featuring some of the then-modern theories about dinosaurs and how they
lived. It aired four episodes from November 22 to November 25, 1992.
</item 53>

<item 54>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 54>

<item 55>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 55>

<item 56>
This Reckless Age
This Reckless Age is a 1932 American pre-Code comedy film directed by Frank Tuttle and starring Charles "Buddy" Rogers and produced and distributed by Paramount
Pictures. The film is based on a Broadway play "The Goose Hangs High" by Lewis Beach.
</item 56>

<item 57>
Miracle of the White Stallions
Miracle of the White Stallions is a 1963 film released by Walt Disney starring Robert Taylor (playing Alois Podhajsky), Lilli Palmer, and Eddie Albert. It is
the story of the evacuation of the Lipizzaner horses from the Spanish Riding School in Vienna during World War II.
</item 57>

<item 58>
Spider-Man (1967 TV series)
Spider - Man is an animated television series in the superhero fiction genre. It was the original animated TV series based on the Spider - Man comic book series
created by writer Stan Lee and designed by artist Steve Ditko, and was jointly produced in Canada (voice acting) and the United States (animation). The first
two seasons aired on the ABC television network, and the third was distributed in syndication. Grantray - Lawrence Animation produced the first season, and
seasons two and three were produced by Krantz Films in New York City. The show starred Paul Soles as Peter Parker (Spider - Man). The series ran from September
9, 1967, to June 14, 1970.
</item 58>

<item 59>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 59>

<item 60>
The Wiz (film)
Diana Ross as Dorothy Michael Jackson as Scarecrow Nipsey Russell as Tin Man Ted Ross as Cowardly Lion Richard Pryor as Herman Smith / The Wiz Lena Horne as
Glinda the Good Witch of the South Mabel King as Evillene / The Wicked Witch of the West Thelma Carpenter as Freida Winzer / Miss One Theresa Merritt as Shelby
Gale / Aunt Em Stanley Greene as Uncle Henry Clinton Jackson as Green Footman # 1 Johnny Brown as Aunt Em's Party
</item 60>

<item 61>
Once Upon a Time... Planet Earth
Il était une fois... notre Terre (English, Once Upon a Time... Planet Earth) is a French animated TV series directed by Albert Barillé. The series was initially
broadcast since 22 December 2008 on France 3. This series was the belated finale of the "Once Upon a Time..." educational television franchise, and its original
premise was set up from "Once Upon a Time... the Earth (and Tomorrow?)", the finale episode of the first series "Once Upon a Time... Man", thus finally going
back to the beginning where it all started and ended. The series' premiere also coincided with the 30th anniversary milestone of the said educational animation
franchise.
</item 61>

<item 62>
Silver Spoons
Silver Spoons is an American sitcom that aired on NBC from September 25, 1982 to May 11, 1986, and in first-run syndication from September 15, 1986 to March 4,
1987. The series was produced by Embassy Television for the first four seasons, until Embassy Communications moved the series to syndication.
</item 62>

<item 63>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 63>

<item 64>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 64>

<item 65>
The Night Before Christmas (1933 film)
The Night Before Christmas, also known as Santa's Toys, is a 1933 American Pre-Code animated short film produced by Walt Disney Productions and released by
United Artists. Part of the "Silly Symphony" series, the film is an adaptation of Clement Clarke Moore's poem "A Visit from St. Nicholas", popularly called "The
Night Before Christmas". The film was directed by Disney animator Wilfred Jackson.
</item 65>

<item 66>
This Is America, Charlie Brown
This Is America, Charlie Brown is an eight-part animated television miniseries, that depicts a series of events in American history featuring characters from
the Charles M. Schulz comic strip "Peanuts". It aired from 1988 to 1989 on CBS. The first four episodes aired as a weekly series in October and November 1988;
the final four episodes aired monthly from February to May 1989.
</item 66>

<item 67>
DinoSquad
DinoSquad is an American animated television series that was produced by DiC Entertainment Corporation and aired on the KEWLopolis block on CBS from November 3,
2007 - September 12, 2009. Reruns of the show used to air in syndication as part of the Cookie Jar Kids Network block. The show ran on Cookie Jar Toons. This
show, along with "Sushi Pack", was one of the last series produced by DiC before the company was acquired by and folded into Cookie Jar. The show was about five
teenagers, each with the power to turn into a respective dinosaur. They use this power to fight the villainous Victor Veloci, who is intent on returning the
world to the age of dinosaurs by turning humans and animals into new mutant dinosaurs and accelerating global warming.
</item 67>

<item 68>
Friend Like Me
``Friend Like Me ''is a song from the 1992 Disney film Aladdin. It was performed by Robin Williams in his role as the Genie. The song was nominated for the
Academy Award for Best Original Song at the 65th Academy Awards and the Golden Globe Award for Best Original Song at the 50th Golden Globe Awards in 1993.
</item 68>

<item 69>
Mickey's Big Game Hunt
Mickey's Big Game Hunt is a 1928 silent short film in Larry Darmour's "Mickey McGuire" series starring a young Mickey Rooney. Directed by Albert Herman, the
two-reel short was released to theaters on December 23, 1928 by FBO.
</item 69>

<item 70>
Big Chuck and Lil' John
Charles "Big Chuck" Schodowski (born June 28, 1934) and "Lil' John" Rinaldi (born January 20, 1946) – together commonly known as Big Chuck and Lil' John – are a
duo of entertainers who served as late-night horror hosts of The Big Chuck and Lil' John Show on television station WJW in Cleveland, Ohio from 1979 to 2007. In
addition to hosting a movie with a live audience, they also performed original sketch comedy routines. At the end of each sketch was a very distinctive laugh
(see external links section below) voiced by comedian/actor Jay Lawrence, who was a disc jockey for KYW radio in Cleveland during the early 1960s.
</item 70>

<item 71>
Cody Martin
Cody Martin (played by Cole Sprouse) is a main character created by Danny Kallis and Jim Geoghan for "The Suite Life of Zack & Cody" and its sequel/spin-off
"The Suite Life on Deck". Cody also appeared on cross-over episodes of other Disney Channel series, such as "That's So Raven", "Wizards of Waverly Place",
"Hannah Montana", "I'm in the Band", "So Random!" and the special, "".
</item 71>

<item 72>
Allison Fonte
After her stint with "the New Mickey Mouse Club", Allison attended Stanford University and was a founding partner in a creative firm in New York City called
Pompei A.D. She spun off part of that company into Allison Fonte Public Relations, also in New York. Allison attended the New Mouseketeers' reunion in May 2001,
along with eight other 1970s Mouseketeers.
</item 72>

<item 73>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 73>

<item 74>
Sport Goofy in Soccermania
Sport Goofy in Soccermania is an animated television special produced by Walt Disney Feature Animation for The Walt Disney Company. It originally aired May 27,
1987 on NBC. During its television debut it was preceded by a mockumentary showing past Goofy cartoons of him always getting everything wrong, and leading into
the cartoon special where the audience is finally shown a competent, athletic Goofy who is the hero.
</item 74>

<item 75>
Royal Parker
Royal Pollokoff (April 8, 1929 – January 8, 2016), better known by the stage name Royal Parker, was an American television personality. In a broadcasting career
spanning the 1940s–1990s, he appeared in various roles, becoming a staple on television screens in the Baltimore, Maryland, area.
</item 75>

<item 76>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 76>

<item 77>
The Mickey Rooney Show
The Mickey Rooney Show (also known as Hey, Mulligan) is an American sitcom that aired from 1954 to 1955 on NBC. The series stars Mickey Rooney (in his first
television role) who was particularly remembered for his starring role in numerous Andy Hardy films made between 1937 and 1958, which overlapped with "Hey
Mulligan".
</item 77>

<item 78>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 78>

<item 79>
Going to the Mat
Going to the Mat is a 2004 Disney Channel Original Movie. It debuted on Disney Channel on March 19, 2004.
</item 79>

<item 80>
Mickey Mouse
Mickey generally appears alongside his girlfriend Minnie Mouse, his pet dog Pluto, his friends Donald Duck and Goofy, and his nemesis Pete, among others (see
Mickey Mouse universe). Though originally characterized as a cheeky lovable rogue, Mickey was rebranded over time as a nice guy, usually seen as an honest and
bodacious hero. In 2009, Disney began to rebrand the character again by putting less emphasis on his friendly, well-meaning persona and reintroducing the more
menacing and stubborn sides of his personality, beginning with the video game "Epic Mickey".
</item 80>

<item 81>
The Lawrence Welk Show
The Lawrence Welk Show is an American televised musical variety show hosted by big band leader Lawrence Welk. The series aired locally in Los Angeles for four
years, from 1951 to 1955, then nationally for another 27 years on ABC from 1955 to 1971, and in first - run syndication from 1971 to 1982. Repeat episodes are
broadcast in the United States by Public Broadcasting Service (PBS) stations. These airings incorporate an original program -- usually, a color broadcast from
1965 through 1982 -- in its entirety. In place of the commercials, newer performance and interview clips from the original stars and / or a family member of the
performers are included; these clips are occasionally updated.
</item 81>

<item 82>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 82>

<item 83>
Chow Hound
Chow Hound is a Looney Tunes (reissued as a Blue Ribbon Merrie Melodies in 1959) animated short directed by Chuck Jones and written by Michael Maltese. Released
June 16, 1951, the voices are performed by Mel Blanc, Bea Benaderet and John T. Smith.
</item 83>

<item 84>
Disney Theatrical Productions
Disney Theatrical Productions Limited (DTP), also known as Disney on Broadway, is the flagship stageplay and musical production company of the Disney Theatrical
Group, a subsidiary of The Walt Disney Studios, a major business unit of The Walt Disney Company.
</item 84>

<item 85>
The Big Broadcast of 1936
The Big Broadcast of 1936 is a 1935 American comedy film directed by Norman Taurog, and is the second in the series of Big Broadcast movies.
</item 85>

<item 86>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory Theatrical release poster Directed by Mel Stuart Produced by Stan Margulies David L. Wolper Screenplay by Roald Dahl Based
on Charlie and the Chocolate Factory by Roald Dahl Starring Gene Wilder Jack Albertson Peter Ostrum Roy Kinnear Julie Dawn Cole Leonard Stone Denise Nickerson
Dodo Denney Paris Themmen Music by Leslie Bricusse Anthony Newley Walter Scharf Cinematography Arthur Ibbetson Edited by David Saxon Production company Wolper
Pictures The Quaker Oats Company Distributed by Paramount Pictures Release date June 30, 1971 (1971 - 06 - 30) (United States) Running time 99 minutes Country
United States Language English Budget $3 million Box office $4 million
</item 86>

<item 87>
Snooper and Blabber
Snooper and Blabber is one of the sequences from "The Quick Draw McGraw Show". This show was produced by Hanna-Barbera between 1959 and 1962.
</item 87>

<item 88>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 88>

<item 89>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 89>

<item 90>
Marvel Comics
While no other Timely character would achieve the success of these "big three", some notable heroes—many of which continue to appear in modern-day retcon
appearances and flashbacks—include the Whizzer, Miss America, the Destroyer, the original Vision, and the Angel. Timely also published one of humor cartoonist
Basil Wolverton's best-known features, "Powerhouse Pepper", as well as a line of children's funny-animal comics featuring popular characters like Super Rabbit
and the duo Ziggy Pig and Silly Seal.
</item 90>

<item 91>
Dumbo
BULLET::::- Verna Felton as Elephant Matriarch, the well-meaning but pompous leader of the elephants who is initially cold toward Dumbo. Felton also voices Mrs.
Jumbo, Dumbo's mother, who speaks only once in the film to give Dumbo's name.
</item 91>

<item 92>
Meet the Robinsons
Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios and released by Walt Disney
Pictures on March 30, 2007. The 47th Disney animated feature film, it was released in standard and Disney Digital 3-D versions. The film is loosely based on
characters from the children's book "A Day with Wilbur Robinson", by William Joyce. The voice cast includes Jordan Fry, Wesley Singerman, Harland Williams, Tom
Kenny, Steve Anderson, Laurie Metcalf, Adam West, Tom Selleck, and Angela Bassett. It was the first film released after then-Pixar executive John Lasseter
became chief creative officer of Walt Disney Animation Studios.
</item 92>

<item 93>
Mickey Kuhn
Theodore Matthew Michael Kuhn, Jr. (born September 21, 1932), known as Mickey Kuhn, is an American former child actor of the 1930s, 1940s and 1950s. He came to
prominence in 1939 playing Beau Wilkes in Gone with the Wind.
</item 93>

<item 94>
Mickey Mouse Disco
Mickey Mouse Disco is an album released by Disneyland Records in 1979. A late entry in the genre of disco, "Mickey Mouse Disco" included disco versions of
Disney songs and Disney-fied versions of disco hits. The album was re-released on CD in 1995, and is currently available for download from iTunes. On April 13,
2019, the original LP was reissued for the annual Record Store Day.
</item 94>

<item 95>
The Parent Trap (1961 film)
The Parent Trap is a 1961 Walt Disney Technicolor film. It stars Hayley Mills (in a dual role), Maureen O'Hara and Brian Keith in a story about teenage twins on
a quest to reunite their divorced parents. The screenplay by the film's director David Swift was based upon the 1949 book Lottie and Lisa (German: Das Doppelte
Lottchen) by Erich Kästner. The Parent Trap was nominated for two Academy Awards, was broadcast on television, saw three television sequels, was remade in 1998
with Lindsay Lohan, and has been released on digital stereo LaserDisc format in 1986 as well as VHS and DVD in 2000. The original film was Mills' second of six
films for Disney.
</item 95>

<item 96>
Mickey's Safari in Letterland
Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game starring the famous cartoon character Mickey Mouse. In this game,
Mickey must collect all of the letters of the alphabet for his museum by going to six different territories (including places inspired by the Yukon and the
Caribbean). There are three levels of difficulty.
</item 96>

<item 97>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 97>

<item 98>
Mickey Mouse
Mickey first appeared in the short Plane Crazy, debuting publicly in the short film Steamboat Willie (1928), one of the first sound cartoons. He went on to
appear in over 130 films, including The Band Concert (1935), Brave Little Tailor (1938), and Fantasia (1940). Mickey appeared primarily in short films, but also
occasionally in feature - length films. Ten of Mickey's cartoons were nominated for the Academy Award for Best Animated Short Film, one of which, Lend a Paw,
won the award in 1942. In 1978, Mickey became the first cartoon character to have a star on the Hollywood Walk of Fame.
</item 98>

<item 99>
Walt Disney World
Designed to supplement Disneyland in Anaheim, California, which had opened in 1955, the complex was developed by Walt Disney in the 1960s. ``The Florida Project
'', as it was known, was intended to present a distinct vision with its own diverse set of attractions. Walt Disney's original plans also called for the
inclusion of an`` Experimental Prototype Community of Tomorrow'' (EPCOT), a planned community intended to serve as a test bed for new city living innovations.
After extensive lobbying, the government of Florida created the Reedy Creek Improvement District, a special government district that essentially gave The Walt
Disney Company the standard powers and autonomy of an incorporated city. Walt Disney died on December 15, 1966, during construction of the complex. Without
Disney spearheading the construction, the company created a resort similar to Disneyland, abandoning experimental concepts for a planned community. Magic
Kingdom was the first theme park to open in the complex, in 1971, followed by Epcot in 1982, Disney's Hollywood Studios in 1989, and the most recent, Disney's
Animal Kingdom in 1998.
</item 99>

<item 100>
Stickin' Around
Stickin' Around is a Canadian animated children's television series from Nelvana, which originally aired on YTV in Canada and on ABC in Australia in 1996 and
Cartoon Network in 2002. In Latin America, it was broadcast by Nickelodeon under the title "Los Grafitos". In United Kingdom it aired on Nickelodeon in 1996 and
Pop in 2004. It was also broadcast on TV Asahi and Disney Channel in Japan and TVNZ 2 in New Zealand. It was also aired in the United States on Fox Kids from
1997 to 1998. As of now, it airs on Qubo as part of its nighttime line until March 26, 2018. However, it returned to Qubo on June 4, 2018 as part of the
network's Qubo Night Owl block until January 2019.
</item 100>
=== END ITEM id=0a69bbe17f1fb3a0 ===

=== ITEM id=11f97cc7fd1603a8 ===
Gold sentences and facts:
Sentence 0: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 0.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 0.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 0.2: The battles included the Battle of Peachtree Creek.
  Fact 0.3: The battles included the Battle of Atlanta.
  Fact 0.4: The battles included the Battle of Ezra Church.
  Fact 0.5: The battles included the Battle of Jonesboro.
  Fact 0.6: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 0.7: Confederate Gen. John Bell Hood's evacuation followed a five-week siege mounted by Union Gen. William Sherman.
  Fact 0.8: Confederate Gen. John Bell Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 1: The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks declined over a decade.
  Fact 1.0: The city's population in 2010 was 44% white (33.3% non-Hispanic white).
  Fact 1.1: The city's population in 2010 was 25.5% black (23% non-Hispanic black).
  Fact 1.2: The city's population in 2010 was 0.7% Native American.
  Fact 1.3: The city's population in 2010 was 12.7% Asian.
  Fact 1.4: Hispanics of any race represented 28.6% of the city's population.
  Fact 1.5: Asians were the fastest-growing segment of the city's population between 2000 and 2010.
  Fact 1.6: The non-Hispanic white population declined 3 percent between 2000 and 2010, the smallest recorded decline in decades.
  Fact 1.7: For the first time since the Civil War, the number of blacks declined over a decade.
Sentence 2: Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen (Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
  Fact 2.0: Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI.
  Fact 2.1: MBI is based in Atlanta.
  Fact 2.2: Jeff Gaffney and his wife Karen (Isla Fisher) live in a nice cul-de-sac with their two children.
  Fact 2.3: The Gaffneys' two children are away at summer camp.
  Fact 2.4: The Gaffneys make the acquaintance of their two new neighbors, Tim (Jon Hamm) and Natalie Jones (Gal Gadot).
  Fact 2.5: Tim is a travel writer whose hobbies include glassblowing.
  Fact 2.6: Natalie is a social media consultant, cooking blogger and philanthropist.
  Fact 2.7: Tim and Natalie are both impossibly good-looking, accomplished and stylish.
  Fact 2.8: Tim and Natalie are overly friendly with the Gaffneys.

Retrieved items:
<item 1>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 1>

<item 2>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 2>

<item 3>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 3>

<item 4>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 4>

<item 5>
The Bronx
Mid-20th century movies set in the Bronx portrayed densely settled, working-class, urban culture. Hollywood films such as From This Day Forward (1946), set in
Highbridge, occasionally delved into Bronx life. Paddy Chayefsky's Academy Award-winning Marty was the most notable examination of working class Bronx life was
also explored by Chayefsky in his 1956 film The Catered Affair, and in the 1993 Robert De Niro/Chazz Palminteri film, A Bronx Tale, Spike Lee's 1999 movie
Summer of Sam, centered in an Italian-American Bronx community, 1994's I Like It Like That that takes place in the predominantly Puerto Rican neighborhood of
the South Bronx, and Doughboys, the story of two Italian-American brothers in danger of losing their bakery thanks to one brother's gambling debts.
</item 5>

<item 6>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 6>

<item 7>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 7>

<item 8>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 8>

<item 9>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 9>

<item 10>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 10>

<item 11>
New York City
New York grew in importance as a trading port while under British rule in the early 1700s. It also became a center of slavery, with 42% of households holding
slaves by 1730, more than any other city other than Charleston, South Carolina. Most slaveholders held a few or several domestic slaves, but others hired them
out to work at labor. Slavery became integrally tied to New York's economy through the labor of slaves throughout the port, and the banks and shipping tied to
the South. Discovery of the African Burying Ground in the 1990s, during construction of a new federal courthouse near Foley Square, revealed that tens of
thousands of Africans had been buried in the area in the colonial years.
</item 11>

<item 12>
Frederic Jones
Frederic Jones (1832 – 8 September 1890) was a New Zealand politician. Originally from England, he settled in the colony in 1863 for health reasons.
</item 12>

<item 13>
Loew's Grand Theatre
Loew's Grand Theater, originally DeGive's Grand Opera House, was a movie theater at the corner of Peachtree and Forsyth Streets in downtown Atlanta, Georgia, in
the United States. It was most famous as the site of the 1939 premiere of "Gone with the Wind", which was attended by the stars of the film, except for the
African Americans who appeared in it, who were also excluded from the souvenir program. (They were to be segregated and be in the "colored-only" regions if they
were to be present in the theaters at all.)
</item 13>

<item 14>
New York (state)
Both the Dutch and the British imported African slaves as laborers to the city and colony; New York had the second - highest population of slaves after
Charleston, South Carolina. Slavery was extensive in New York City and some agricultural areas. The state passed a law for the gradual abolition of slavery soon
after the Revolutionary War, but the last slave in New York was not freed until 1827.
</item 14>

<item 15>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 15>

<item 16>
Jones Point, New York
Jones Point is a hamlet located in the town of Stony Point in Rockland County in the state of New York, United States. Located north of Tomkins Cove; east of
Bear Mountain State Park; south of Iona Island; and west of the Hudson River. It is directly across the Hudson River from the city of Peekskill and lies at the
foot of Dunderberg Mountain.
</item 16>

<item 17>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 17>

<item 18>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 18>

<item 19>
List of numbered streets in Manhattan
122nd Street is mentioned in the movie Taxi Driver by main character Travis Bickle as the location where a fellow cab driver is assaulted with a knife. The
street and the surrounding neighborhood of Harlem is then referred to as "Mau Mau Land" by another character named Wizard, slang indicating it is a majority
black area.
</item 19>

<item 20>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 20>
=== END ITEM id=11f97cc7fd1603a8 ===
