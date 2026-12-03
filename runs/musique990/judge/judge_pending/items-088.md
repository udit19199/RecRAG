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

This file has 3 items.

=== ITEM id=17268ff1504cdf82 ===
Gold sentences and facts:
Sentence 0: Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school. After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book superheroes and villains.
  Fact 0.0: Smallville is an American television series.
  Fact 0.1: Smallville is developed by writer-producers Alfred Gough and Miles Millar.
  Fact 0.2: Smallville is based on the DC Comics character Superman.
  Fact 0.3: Superman was created by Jerry Siegel and Joe Shuster.
  Fact 0.4: Smallville was initially broadcast by The WB.
  Fact 0.5: Smallville premiered on October 16, 2001.
  Fact 0.6: The WB and UPN merged to form The CW after Smallville's fifth season.
  Fact 0.7: The CW is the later United States broadcaster of Smallville.
  Fact 0.8: Smallville ended its tenth and final season on May 13, 2011.
  Fact 0.9: Smallville follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman.
  Fact 0.10: The first four seasons of Smallville focus on Clark and his friends in high school.
  Fact 0.11: After season five, Smallville ventures into adult settings.
  Fact 0.12: After season five, Smallville eventually focuses on Clark's career at the Daily Planet.
  Fact 0.13: After season five, Smallville introduces other DC comic-book superheroes and villains.
Sentence 1: "Finale" is the title of the two-episode series finale of the superhero television series "Smallville". The episodes are the 21st and 22nd of the 10th season, and the 216th and 217th episodes overall. The finale originally aired on The CW in the United States on May 13, 2011. The first half was written by Al Septien and Turi Meyer, and directed by Kevin G. Fair, and the second half was written by Kelly Souders and Brian Peterson, and directed by Greg Beeman.
  Fact 1.0: 'Finale' is the title of the two-episode series finale of the superhero television series 'Smallville'.
  Fact 1.1: The Finale episodes are the 21st and 22nd of the 10th season of Smallville.
  Fact 1.2: The Finale episodes are the 216th and 217th episodes of Smallville overall.
  Fact 1.3: The Finale originally aired on The CW in the United States on May 13, 2011.
  Fact 1.4: The first half of the Finale was written by Al Septien and Turi Meyer.
  Fact 1.5: The first half of the Finale was directed by Kevin G. Fair.
  Fact 1.6: The second half of the Finale was written by Kelly Souders and Brian Peterson.
  Fact 1.7: The second half of the Finale was directed by Greg Beeman.

Retrieved items:
<item 1>
Star Trek
While the show initially enjoyed high ratings, the average rating of the show at the end of its first season dropped to 52nd out of 94 programs. Unhappy with
the show's ratings, NBC threatened to cancel the show during its second season. The show's fan base, led by Bjo Trimble, conducted an unprecedented letter -
writing campaign, petitioning the network to keep the show on the air. NBC renewed the show, but moved it from primetime to the ``Friday night death slot '',
and substantially reduced its budget. In protest Roddenberry resigned as producer and reduced his direct involvement in Star Trek, which led to Fred Freiberger
becoming producer for the show's third and final season. Despite another letter - writing campaign, NBC cancelled the series after three seasons and 79
episodes.
</item 1>

<item 2>
True Blood (season 7)
The seventh and final season of the HBO supernatural drama series True Blood premiered on June 22, 2014 and contained ten episodes. The season was ordered on
July 15, 2013. At the beginning of September it was announced that it would be the final season. The season was preceded by a farewell special entitled
``Farewell to Bon Temps '', in which executive producers Alan Ball and Brian Buckner united with various cast members to reminisce about the series and gave a
special preview of the final season.
</item 2>

<item 3>
The Wire
The Wire Intertitle from season 2 Genre Crime drama Serial drama Created by David Simon Starring see List of The Wire characters Theme music composer Tom Waits
Opening theme ``Way Down in the Hole ''by The Blind Boys of Alabama (season 1) Tom Waits (season 2) The Neville Brothers (season 3) DoMaJe (season 4) Steve
Earle (season 5) Ending theme`` The Fall'' by Blake Leyh Country of origin United States Original language (s) English No. of seasons 5 No. of episodes 60 (list
of episodes) Production Executive producer (s) David Simon Robert F. Colesberry Nina Kostroff Noble Producer (s) Karen L. Thorson Ed Burns Joe Chappelle George
Pelecanos Eric Overmyer Location (s) Baltimore, Maryland Camera setup Single - camera Running time 55 -- 60 minutes 93 minutes (series finale) Production
company (s) Blown Deadline Productions HBO Distributor Warner Bros.
</item 3>

<item 4>
The One with Monica and Chandler's Wedding
``The One with Monica and Chandler's Wedding ''is a double length episode of the television sitcom Friends. It first aired on May 17, 2001 as the finale of
season seven. It is usually broadcast in a one - hour slot and presented on DVD as one complete episode, but when the episodes are split the two parts are
differentiated by the suffixes Part 1 and Part 2. For his guest appearance, Gary Oldman was nominated for the Primetime Emmy Award for Outstanding Guest Actor
in a Comedy Series.
</item 4>

<item 5>
The Finale (Seinfeld)
``The Finale ''is the two - part series finale of the American sitcom Seinfeld. They are the 179th and 180th episodes of the show and the 23rd and 24th episodes
of the ninth season. It aired on NBC May 14, 1998 to an audience of 76 million viewers. Its initial running time was 1 hour and 15 minutes.
</item 5>

<item 6>
The Sopranos (season 6)
The sixth and final season of the HBO drama series The Sopranos was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu - ray on December 19, 2006. The second part was released on DVD and Blu - ray on October 23, 2007.
</item 6>

<item 7>
Finale (Smallville)
"Finale" is the title of the two-episode series finale of the superhero television series "Smallville". The episodes are the 21st and 22nd of the 10th season,
and the 216th and 217th episodes overall. The finale originally aired on The CW in the United States on May 13, 2011. The first half was written by Al Septien
and Turi Meyer, and directed by Kevin G. Fair, and the second half was written by Kelly Souders and Brian Peterson, and directed by Greg Beeman.
</item 7>

<item 8>
The Sopranos (season 6)
The sixth and final season of the HBO drama series "The Sopranos" was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu-ray on December 19, 2006. The second part was released on DVD and Blu-ray on October 23, 2007.
</item 8>

<item 9>
The Quarterback (Glee)
``The Quarterback ''is the third episode of the fifth season of the American musical television series Glee, and the ninety - first episode overall. Written by
all three of the show's creators -- Ryan Murphy, Brad Falchuk and Ian Brennan -- and directed by Falchuk, it first aired on Fox in the United States on October
10, 2013. The episode features the death of character Finn Hudson, and a tribute to Finn and to actor Cory Monteith, who played Finn starting with the show's
pilot, and who died on July 13, 2013. The episode's plot centers on the impact Finn's death has on the characters, specifically Kurt Hummel (Chris Colfer), Will
Schuester (Matthew Morrison), Santana Lopez (Naya Rivera), Noah Puckerman (Mark Salling), and Rachel Berry (Lea Michele).
</item 9>

<item 10>
The Invitations
"The Invitations" is the 22nd and final episode of the seventh season of "Seinfeld" and the 134th overall episode. It originally aired on May 16, 1996, and is
notable as being the last episode written by co-creator Larry David before he left the series at the end of this season. He did return, however, to write the
series finale in 1998. This episode was directed by Andy Ackerman.
</item 10>
=== END ITEM id=17268ff1504cdf82 ===

=== ITEM id=d027c489007c03bc ===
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
The Lawrence Welk Show
The Lawrence Welk Show is an American televised musical variety show hosted by big band leader Lawrence Welk. The series aired locally in Los Angeles for four
years, from 1951 to 1955, then nationally for another 27 years on ABC from 1955 to 1971, and in first - run syndication from 1971 to 1982. Repeat episodes are
broadcast in the United States by Public Broadcasting Service (PBS) stations. These airings incorporate an original program -- usually, a color broadcast from
1965 through 1982 -- in its entirety. In place of the commercials, newer performance and interview clips from the original stars and / or a family member of the
performers are included; these clips are occasionally updated.
</item 1>

<item 2>
Chow Hound
Chow Hound is a Looney Tunes (reissued as a Blue Ribbon Merrie Melodies in 1959) animated short directed by Chuck Jones and written by Michael Maltese. Released
June 16, 1951, the voices are performed by Mel Blanc, Bea Benaderet and John T. Smith.
</item 2>

<item 3>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 3>

<item 4>
Mickey Mouse Disco
Mickey Mouse Disco is an album released by Disneyland Records in 1979. A late entry in the genre of disco, "Mickey Mouse Disco" included disco versions of
Disney songs and Disney-fied versions of disco hits. The album was re-released on CD in 1995, and is currently available for download from iTunes. On April 13,
2019, the original LP was reissued for the annual Record Store Day.
</item 4>

<item 5>
Building a Building
Building a Building is a 1933 American animated short film produced by Walt Disney Production and released by United Artists. A remake of the 1928 Oswald the
Lucky Rabbit film "Sky Scrappers", the cartoon depicts Mickey Mouse working at a construction site under the supervision of Peg-Leg Pete while Minnie Mouse is
selling box lunches to the workers. It was directed by David Hand, his first directorial assignment at Disney, and features the voices of Walt Disney as Mickey,
Marcellite Garner as Minnie, and Billy Bletcher as Pete.
</item 5>

<item 6>
The Swift Show
The Swift Show is an American variety/game show that aired on Thursdays at 8:30pm EST on NBC premiering April 1, 1948 and running to 1949.
</item 6>

<item 7>
This Is America, Charlie Brown
This Is America, Charlie Brown is an eight-part animated television miniseries, that depicts a series of events in American history featuring characters from
the Charles M. Schulz comic strip "Peanuts". It aired from 1988 to 1989 on CBS. The first four episodes aired as a weekly series in October and November 1988;
the final four episodes aired monthly from February to May 1989.
</item 7>

<item 8>
Disney Theatrical Productions
Disney Theatrical Productions Limited (DTP), also known as Disney on Broadway, is the flagship stageplay and musical production company of the Disney Theatrical
Group, a subsidiary of The Walt Disney Studios, a major business unit of The Walt Disney Company.
</item 8>

<item 9>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 9>

<item 10>
Fol-de-Rol
Fol-de-Rol is a prime-time family variety special in the USA that was set at a medieval fair, produced by Sid and Marty Krofft and based on their 1968 live
puppet show. It was broadcast by ABC on February 27, 1972. It was directed by Tony Charmoli and scripted by David Robison, Les Pine, Jerry Mayer and Dennis
Kleinhole.
</item 10>

<item 11>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 11>

<item 12>
Marvel Comics
Walt Disney Parks and Resorts plans on creating original Marvel attractions at their theme parks, with Hong Kong Disneyland becoming the first Disney theme park
to feature a Marvel attraction. Due to the licensing agreement with Universal Studios, signed prior to Disney's purchase of Marvel, Walt Disney World and Tokyo
Disney are barred from having Marvel characters in their parks. However, this only includes characters Universal is currently using, other characters in their
"families" (X-Men, Avengers, Fantastic Four, etc.), and the villains associated with said characters. This clause has allowed Walt Disney World to have meet and
greets, merchandise, attractions and more with other Marvel characters not associated with the characters at Islands of Adventures, such as Star-Lord and Gamora
from Guardians of the Galaxy as well as Baymax and Hiro from Big Hero 6.
</item 12>

<item 13>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 13>

<item 14>
Mickey Kuhn
Theodore Matthew Michael Kuhn, Jr. (born September 21, 1932), known as Mickey Kuhn, is an American former child actor of the 1930s, 1940s and 1950s. He came to
prominence in 1939 playing Beau Wilkes in Gone with the Wind.
</item 14>

<item 15>
Mickey's Safari in Letterland
Mickey's Safari in Letterland is a 1993 educational Nintendo Entertainment System video game starring the famous cartoon character Mickey Mouse. In this game,
Mickey must collect all of the letters of the alphabet for his museum by going to six different territories (including places inspired by the Yukon and the
Caribbean). There are three levels of difficulty.
</item 15>

<item 16>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 16>

<item 17>
Mickey Mouse
Mickey generally appears alongside his girlfriend Minnie Mouse, his pet dog Pluto, his friends Donald Duck and Goofy, and his nemesis Pete, among others (see
Mickey Mouse universe). Though originally characterized as a cheeky lovable rogue, Mickey was rebranded over time as a nice guy, usually seen as an honest and
bodacious hero. In 2009, Disney began to rebrand the character again by putting less emphasis on his friendly, well-meaning persona and reintroducing the more
menacing and stubborn sides of his personality, beginning with the video game "Epic Mickey".
</item 17>

<item 18>
Disney Parks, Experiences and Products
Disney Parks, Experiences and Products, Inc., formerly Walt Disney Parks and Resorts Worldwide, Inc. and informally known as Disney Parks, is one of The Walt
Disney Company's four major business segments and a subsidiary. It was founded in 1971, following the opening of Magic Kingdom at Walt Disney World Resort in
Bay Lake, Florida just outside of Orlando, Florida.
</item 18>

<item 19>
Mickey Mouse
Mickey first appeared in the short Plane Crazy, debuting publicly in the short film Steamboat Willie (1928), one of the first sound cartoons. He went on to
appear in over 130 films, including The Band Concert (1935), Brave Little Tailor (1938), and Fantasia (1940). Mickey appeared primarily in short films, but also
occasionally in feature - length films. Ten of Mickey's cartoons were nominated for the Academy Award for Best Animated Short Film, one of which, Lend a Paw,
won the award in 1942. In 1978, Mickey became the first cartoon character to have a star on the Hollywood Walk of Fame.
</item 19>

<item 20>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 20>

<item 21>
Sport Goofy in Soccermania
Sport Goofy in Soccermania is an animated television special produced by Walt Disney Feature Animation for The Walt Disney Company. It originally aired May 27,
1987 on NBC. During its television debut it was preceded by a mockumentary showing past Goofy cartoons of him always getting everything wrong, and leading into
the cartoon special where the audience is finally shown a competent, athletic Goofy who is the hero.
</item 21>

<item 22>
Zorro and Son
Zorro and Son is an American television Western based on the character Zorro that aired on CBS. Created by Walt Disney Television, the series stars Henry Darrow
as Zorro (Don Diego) and Paul Regina as his son Zorro Jr. (Don Carlos).
</item 22>

<item 23>
Walt Disney World
The Walt Disney World Resort, commonly known as Walt Disney World, or often just as Disney World, is an entertainment complex in Bay Lake and Lake Buena Vista,
Florida, near Orlando and Kissimmee, Florida. Opened on October 1, 1971, the resort is owned and operated by Walt Disney Parks, Experiences and Consumer
Products, a division of The Walt Disney Company. It was initially operated by Walt Disney World Company. The property covers 27,258 acres (43 sq mi; 110 km),
featuring four theme parks, two water parks, twenty - seven themed resort hotels, nine non-Disney hotels, several golf courses, a camping resort, and other
entertainment venues, including the outdoor shopping center Disney Springs.
</item 23>

<item 24>
Once Upon a Time in Wonderland
Once Upon a Time in Wonderland is an American fantasy - drama series that aired on ABC from October 10, 2013 to April 3, 2014. It was created by Edward Kitsis,
Adam Horowitz, Zack Estrin, and Jane Espenson for ABC Studios. The program is a spin - off of the prior ABC series Once Upon a Time and aired on ABC at 8: 00 pm
Eastern / 7: 00 pm Central on Thursday nights in the 2013 -- 14 television season beginning October 10, 2013.
</item 24>

<item 25>
The Mickey Rooney Show
The Mickey Rooney Show (also known as Hey, Mulligan) is an American sitcom that aired from 1954 to 1955 on NBC. The series stars Mickey Rooney (in his first
television role) who was particularly remembered for his starring role in numerous Andy Hardy films made between 1937 and 1958, which overlapped with "Hey
Mulligan".
</item 25>

<item 26>
Mickey's Big Game Hunt
Mickey's Big Game Hunt is a 1928 silent short film in Larry Darmour's "Mickey McGuire" series starring a young Mickey Rooney. Directed by Albert Herman, the
two-reel short was released to theaters on December 23, 1928 by FBO.
</item 26>

<item 27>
BBC Television
BBC Television returned on 7 June 1946 at 15:00. Jasmine Bligh, one of the original announcers, made the first announcement, saying, 'Good afternoon everybody.
How are you? Do you remember me, Jasmine Bligh?'. The Mickey Mouse cartoon of 1939 was repeated twenty minutes later.[unreliable source?] Alexandra Palace was
the home base of the channel until the early 1950s when the majority of production moved into the newly acquired Lime Grove Studios.[original research?]
</item 27>

<item 28>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 28>

<item 29>
Meet the Robinsons
Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios and released by Walt Disney
Pictures on March 30, 2007. The 47th Disney animated feature film, it was released in standard and Disney Digital 3-D versions. The film is loosely based on
characters from the children's book "A Day with Wilbur Robinson", by William Joyce. The voice cast includes Jordan Fry, Wesley Singerman, Harland Williams, Tom
Kenny, Steve Anderson, Laurie Metcalf, Adam West, Tom Selleck, and Angela Bassett. It was the first film released after then-Pixar executive John Lasseter
became chief creative officer of Walt Disney Animation Studios.
</item 29>

<item 30>
Sterling Holloway
Sterling Price Holloway Jr. (January 4, 1905 -- November 22, 1992) was an American character actor and voice actor who appeared in over 100 films and 40
television shows. He was also a voice actor for The Walt Disney Company, well known for his distinctive tenor voice, and served as the original voice of the
title character in Walt Disney's Winnie the Pooh.
</item 30>

<item 31>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 31>

<item 32>
Phantom Blot
The Phantom Blot is a fictional character featured in various media by The Walt Disney Company. He is an enemy of Mickey Mouse. He first appeared in the "Mickey
Mouse" comic strip adventure "Mickey Mouse Outwits the Phantom Blot" by Floyd Gottfredson, which was published in the form of daily strips from May 20 to
September 9, 1939.
</item 32>

<item 33>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 33>

<item 34>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 34>

<item 35>
The Pointer
The cartoon follows Mickey Mouse as he tries to teach his dog Pluto to be a pointer dog during a quail hunt. It was directed by Clyde Geronimi and features the
voices of Walt Disney as Mickey and Lee Millar as Pluto.
</item 35>

<item 36>
Clarabelle Cow
Clarabelle Cow is a Disney fictional character within the Mickey Mouse universe of characters. Clarabelle Cow was created by Walt Disney and Ub Iwerks in 1928.
Clarabelle is one of Minnie Mouse's best friends and is usually depicted as the girlfriend of Horace Horsecollar, although she has also been paired with Goofy
occasionally (especially in the Super Goof comic book series). Clarabelle has remained a supporting character in the United States; only in Italy has she been
treated as a major character.
</item 36>

<item 37>
Welcome to Pooh Corner
Welcome to Pooh Corner is a live-action/puppet television series that aired on Disney Channel, featuring the characters from the Winnie the Pooh universe
portrayed by actors in human-sized puppet suits, except Roo, who was originally a traditional puppet. The animatronic costumes used for the characters were
created by Alchemy II, Inc., headed by Ken Forsse who later created Teddy Ruxpin. The show was first aired on April 18, 1983, the day The Disney Channel was
launched. Its timeslot for its early run was at 8:30 a.m. Eastern/Pacific Time, making it the third program of The Disney Channel's 16 (later 18) hour
programming day. Reruns of the show aired on The Disney Channel until at least January 1997.
</item 37>

<item 38>
Mickey's Revue
Mickey's Revue is a 1932 Walt Disney cartoon, directed by Wilfred Jackson, which features Mickey Mouse, Minnie Mouse, Horace Horsecollar and Clarabelle Cow
performing a song and dance show.
</item 38>

<item 39>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 39>

<item 40>
Winnie-the-Pooh
On 19 February 2007 Disney lost a court case in Los Angeles which ruled their ``misguided claims ''to dispute the licensing agreements with Slesinger, Inc. were
unjustified, but a federal ruling of 28 September 2009, again from Judge Florence - Marie Cooper, determined that the Slesinger family had granted all trademark
and copyright rights to Disney, although Disney must pay royalties for all future use of the characters. Both parties have expressed satisfaction with the
outcome.
</item 40>

<item 41>
Stickin' Around
Stickin' Around is a Canadian animated children's television series from Nelvana, which originally aired on YTV in Canada and on ABC in Australia in 1996 and
Cartoon Network in 2002. In Latin America, it was broadcast by Nickelodeon under the title "Los Grafitos". In United Kingdom it aired on Nickelodeon in 1996 and
Pop in 2004. It was also broadcast on TV Asahi and Disney Channel in Japan and TVNZ 2 in New Zealand. It was also aired in the United States on Fox Kids from
1997 to 1998. As of now, it airs on Qubo as part of its nighttime line until March 26, 2018. However, it returned to Qubo on June 4, 2018 as part of the
network's Qubo Night Owl block until January 2019.
</item 41>

<item 42>
The Night Before Christmas (1933 film)
The Night Before Christmas, also known as Santa's Toys, is a 1933 American Pre-Code animated short film produced by Walt Disney Productions and released by
United Artists. Part of the "Silly Symphony" series, the film is an adaptation of Clement Clarke Moore's poem "A Visit from St. Nicholas", popularly called "The
Night Before Christmas". The film was directed by Disney animator Wilfred Jackson.
</item 42>

<item 43>
Copyright Term Extension Act
Since 1990, The Walt Disney Company had lobbied for copyright extension. The legalisation delayed the entry into the public domain of the earliest Mickey Mouse
movies, leading detractors to the nickname ``The Mickey Mouse Protection Act ''.
</item 43>

<item 44>
Walt Disney World
Designed to supplement Disneyland in Anaheim, California, which had opened in 1955, the complex was developed by Walt Disney in the 1960s. ``The Florida Project
'', as it was known, was intended to present a distinct vision with its own diverse set of attractions. Walt Disney's original plans also called for the
inclusion of an`` Experimental Prototype Community of Tomorrow'' (EPCOT), a planned community intended to serve as a test bed for new city living innovations.
After extensive lobbying, the government of Florida created the Reedy Creek Improvement District, a special government district that essentially gave The Walt
Disney Company the standard powers and autonomy of an incorporated city. Walt Disney died on December 15, 1966, during construction of the complex. Without
Disney spearheading the construction, the company created a resort similar to Disneyland, abandoning experimental concepts for a planned community. Magic
Kingdom was the first theme park to open in the complex, in 1971, followed by Epcot in 1982, Disney's Hollywood Studios in 1989, and the most recent, Disney's
Animal Kingdom in 1998.
</item 44>

<item 45>
Baby Buggy Bunny
Baby Buggy Bunny is a "Merrie Melodies" animated short directed by Chuck Jones and written by Michael Maltese, released in 1954. The story is about a dwarf
gangster named "Babyface" Finster (based on gangster Baby Face Nelson) who, after a clever bank robbery, loses his ill-gotten gains down Bugs Bunny's rabbit
hole, forcing him to don the disguise of an orphan baby to get it back.
</item 45>

<item 46>
Snooper and Blabber
Snooper and Blabber is one of the sequences from "The Quick Draw McGraw Show". This show was produced by Hanna-Barbera between 1959 and 1962.
</item 46>

<item 47>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 47>

<item 48>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 48>

<item 49>
The Mickey Mouse Club
The Mickey Mouse Club is an American variety television show that aired intermittently from 1955 to 1996 and returned in 2017 to social media. Created by Walt
Disney and produced by Walt Disney Productions, the program was first televised in 1955 by ABC, featuring a regular but ever - changing cast of mostly teen
performers. ABC broadcast reruns weekday afternoons during the 1958 -- 1959 season, airing right after American Bandstand. The show was revived after its
initial 1955 -- 1959 run on ABC, first from 1977 -- 1979 for first - run syndication, again from 1989 -- 1996 as The All - New Mickey Mouse Club (also known to
fans as MMC from 1993 -- 1996) airing exclusively on cable television's The Disney Channel, then rebooted in 2017 with the moniker Club Mickey Mouse airing
exclusively on internet social media.
</item 49>

<item 50>
The Proud Family
"The Proud Family" was created by Walt Disney Animation Studios animator Bruce W. Smith and was produced by Jambalaya Studios. Originally piloted for Disney's
One Saturday Morning, then Nickelodeon, it was eventually picked up by Disney Channel and started airing in September 2001. An original pilot was made and
produced by Nickelodeon in 1999 but was never shown to the public resulting in Nickelodeon passing the show on. Many of the later episodes of "The Proud Family"
were produced using Adobe Flash.
</item 50>
=== END ITEM id=d027c489007c03bc ===

=== ITEM id=6949f1b0f6f833d8 ===
Gold sentences and facts:
Sentence 0: In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
  Fact 0.0: In 1964, CBS established its own UK distribution.
  Fact 0.1: In 1964, CBS established its own UK distribution with the acquisition of Oriole Records.
Sentence 1: Then Came Bronson is an American adventure/drama television series starring Michael Parks that aired on NBC. It was created by Denne Bart Petitclerc, and produced by MGM Television. "Then Came Bronson" began with a television film pilot that aired on NBC on March 24, 1969; the pilot was also released in Europe as a theatrical feature film. This was followed by a single season of 26 episodes airing between September 17, 1969 and April 1, 1970.
  Fact 1.0: Then Came Bronson is an American adventure/drama television series.
  Fact 1.1: Then Came Bronson stars Michael Parks.
  Fact 1.2: Then Came Bronson aired on NBC.
  Fact 1.3: Then Came Bronson was created by Denne Bart Petitclerc.
  Fact 1.4: Then Came Bronson was produced by MGM Television.
  Fact 1.5: Then Came Bronson began with a television film pilot.
  Fact 1.6: The Then Came Bronson pilot aired on NBC on March 24, 1969.
  Fact 1.7: The Then Came Bronson pilot was also released in Europe as a theatrical feature film.
  Fact 1.8: Then Came Bronson was followed by a single season of 26 episodes.
  Fact 1.9: The single season of Then Came Bronson aired between September 17, 1969 and April 1, 1970.
Sentence 2: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 2.0: The television industry developed in New York.
  Fact 2.1: The television industry is a significant employer in the city's economy.
  Fact 2.2: The three major American broadcast networks are all headquartered in New York.
  Fact 2.3: The three major American broadcast networks are ABC, CBS, and NBC.
  Fact 2.4: Many cable networks are based in New York City.
  Fact 2.5: Cable networks based in the city include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 2.6: The City of New York operates a public broadcast service, NYCTV.
  Fact 2.7: NYCTV has produced several original Emmy Award-winning shows.
  Fact 2.8: The Emmy Award-winning NYCTV shows cover music and culture in city neighborhoods and city government.

Retrieved items:
<item 1>
Sky UK
Sky UK Limited (formerly British Sky Broadcasting or BSkyB) is a British telecommunications company which serves the United Kingdom. Sky provides television and
broadband internet services and fixed line telephone services to consumers and businesses in the United Kingdom. It is the UK's largest pay-TV broadcaster with
11 million customers as of 2015. It was the UK's most popular digital TV service until it was overtaken by Freeview in April 2007. Its corporate headquarters
are based in Isleworth.
</item 1>

<item 2>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 2>

<item 3>
BBC Television
The domestic TV BBC television channels are broadcast without any commercial advertising and collectively they account for more than 30% of all UK viewing. The
services are funded by a television licence.
</item 3>

<item 4>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 4>

<item 5>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 5>

<item 6>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 6>

<item 7>
Sky UK
The service started on 1 September 1993 based on the idea from the then chief executive officer, Sam Chisholm and Rupert Murdoch, of converting the company
business strategy to an entirely fee-based concept. The new package included four channels formerly available free-to-air, broadcasting on Astra's satellites,
as well as introducing new channels. The service continued until the closure of BSkyB's analogue service on 27 September 2001, due to the launch and expansion
of the Sky Digital platform. Some of the channels did broadcast either in the clear or soft encrypted (whereby a Videocrypt decoder was required to decode,
without a subscription card) prior to their addition to the Sky Multichannels package. Within two months of the launch, BSkyB gained 400,000 new subscribers,
with the majority taking at least one premium channel as well, which helped BSkyB reach 3.5 million households by mid-1994. Michael Grade criticized the
operations in front of the Select Committee on National Heritage, mainly for the lack of original programming on many of the new channels.
</item 7>

<item 8>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 8>

<item 9>
Then Came Bronson
Then Came Bronson is an American adventure/drama television series starring Michael Parks that aired on NBC. It was created by Denne Bart Petitclerc, and
produced by MGM Television. "Then Came Bronson" began with a television film pilot that aired on NBC on March 24, 1969; the pilot was also released in Europe as
a theatrical feature film. This was followed by a single season of 26 episodes airing between September 17, 1969 and April 1, 1970.
</item 9>

<item 10>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 10>
=== END ITEM id=6949f1b0f6f833d8 ===
