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

This file has 4 items.

=== ITEM id=4983c01829ee8693 ===
Gold sentences and facts:
Sentence 0: Morris Mike Medavoy (born January 21, 1941) is an American film producer and executive, co-founder of Orion Pictures (1978), former chairman of TriStar Pictures, former head of production for United Artists (1974–1978) and current chairman and CEO of Phoenix Pictures.
  Fact 0.0: Morris Mike Medavoy was born January 21, 1941.
  Fact 0.1: Morris Mike Medavoy is an American film producer and executive.
  Fact 0.2: Morris Mike Medavoy is a co-founder of Orion Pictures (1978).
  Fact 0.3: Morris Mike Medavoy is a former chairman of TriStar Pictures.
  Fact 0.4: Morris Mike Medavoy is a former head of production for United Artists (1974–1978).
  Fact 0.5: Morris Mike Medavoy is the current chairman and CEO of Phoenix Pictures.
Sentence 1: Yankovic and Levey wrote the film after Yankovic's second studio album, looking to apply the musician's parody and comedy to film, and chose the approach of George being a straight man with a vivid imagination to support the inclusion of parodies within the film. They struggled with finding a film production company for financing the film, but were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million. Principal filming took place around Tulsa, Oklahoma, with many of the extras for the film from the Tulsa and Dallas, Texas areas.
  Fact 1.0: Yankovic and Levey wrote the film after Yankovic's second studio album.
  Fact 1.1: Yankovic and Levey wanted to apply the musician's parody and comedy to film.
  Fact 1.2: Yankovic and Levey chose the approach of George being a straight man with a vivid imagination.
  Fact 1.3: This approach supported the inclusion of parodies within the film.
  Fact 1.4: Yankovic and Levey struggled with finding a film production company for financing the film.
  Fact 1.5: Yankovic and Levey were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million.
  Fact 1.6: Principal filming took place around Tulsa, Oklahoma.
  Fact 1.7: Many of the extras for the film came from the Tulsa and Dallas, Texas areas.

Retrieved items:
<item 1>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 1>

<item 2>
Edward Fokczyński
Edward Fokczyński was one of the four directors of the AVA Radio Company, an electronics firm established in Warsaw, Poland, in 1929. AVA produced radio
equipment for the Polish General Staff's Cipher Bureau, which was responsible for the radio communications of the General Staff's Intelligence Section ("Oddział
II").
</item 2>

<item 3>
Videodrome
Videodrome is a 1983 Canadian science fiction body horror film written and directed by David Cronenberg and starring James Woods, Sonja Smits, and Deborah
Harry. Set in Toronto during the early 1980s, it follows the CEO of a small UHF television station who stumbles upon a broadcast signal featuring extreme
violence and torture. The layers of deception and mind-control conspiracy unfold as he uncovers the signal's source, and loses touch with reality in a series of
increasingly bizarre and violent organic hallucinations.
</item 3>

<item 4>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 4>

<item 5>
James G. Sterchi
James Gilbert Sterchi (June 23, 1867 – December 9, 1932) was an American businessman, best known as the cofounder and head of the furniture wholesaler, Sterchi
Brothers Furniture Company. At its height, Sterchi Brothers was the world's largest furniture store chain, with sixty-five stores across the southeastern United
States and a worldwide customer base. In 1946, the company became the first Knoxville-based firm to be listed on the New York Stock Exchange. The company's
ten-story headquarters, now called Sterchi Lofts, stands prominently along Knoxville's skyline, and Sterchi's home in northern Knoxville, Stratford Mansion, is
listed on the National Register of Historic Places.
</item 5>

<item 6>
Amblin Entertainment
Amblin Entertainment is an American film production company founded by director and producer Steven Spielberg, and film producers Kathleen Kennedy and Frank
Marshall in 1981. The company's headquarters are located on the backlot of Universal Studios in Universal City, California. The company distributes all of the
films from Amblin Partners under the Amblin Entertainment name.
</item 6>

<item 7>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 7>

<item 8>
Big Chuck and Lil' John
Charles "Big Chuck" Schodowski (born June 28, 1934) and "Lil' John" Rinaldi (born January 20, 1946) – together commonly known as Big Chuck and Lil' John – are a
duo of entertainers who served as late-night horror hosts of The Big Chuck and Lil' John Show on television station WJW in Cleveland, Ohio from 1979 to 2007. In
addition to hosting a movie with a live audience, they also performed original sketch comedy routines. At the end of each sketch was a very distinctive laugh
(see external links section below) voiced by comedian/actor Jay Lawrence, who was a disc jockey for KYW radio in Cleveland during the early 1960s.
</item 8>

<item 9>
UHF (film)
Yankovic and Levey wrote the film after Yankovic's second studio album, looking to apply the musician's parody and comedy to film, and chose the approach of
George being a straight man with a vivid imagination to support the inclusion of parodies within the film. They struggled with finding a film production company
for financing the film, but were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million. Principal filming
took place around Tulsa, Oklahoma, with many of the extras for the film from the Tulsa and Dallas, Texas areas.
</item 9>

<item 10>
USA Up All Night
USA Up All Night (also known as Up All Night and Up All Night with Rhonda Shear) is an American cable television series that aired weekly on Friday and Saturday
nights on the USA Network. The show aired from 1989 to 1998.
</item 10>

<item 11>
Ernest P. Worrell
Ernest P. Worrell is a fictional character portrayed by American actor Jim Varney in a series of television commercials, primarily shot on digital video (a
novelty at the time), and later in a television series (Hey Vern, It's Ernest!) as well as a series of feature films. Ernest was created by the Nashville
advertising agency Carden & Cherry and was used in various local television ad campaigns. The only national products he promoted were The Coca - Cola Company's
sodas, Chex, and Taco John's. The first Ernest commercial, filmed in 1980, advertised an appearance by the Dallas Cowboys Cheerleaders at Beech Bend Park, an
amusement park near Bowling Green, Kentucky. The format of the commercials seldom varied.
</item 11>

<item 12>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 12>

<item 13>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 13>

<item 14>
The Man from U.N.C.L.E.
Originally, co-creator Sam Rolfe wanted to leave the meaning of U.N.C.L.E. ambiguous so it could refer to either ``Uncle Sam ''or the United Nations. Concerns
by Metro - Goldwyn - Mayer's (MGM) legal department about using`` U.N.'' for commercial purposes resulted in the producers' clarification that U.N.C.L.E. was an
acronym for the United Network Command for Law and Enforcement. Each episode had an ``acknowledgement ''to the U.N.C.L.E. in the end titles.
</item 14>

<item 15>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 15>

<item 16>
The Cube (film)
The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and
directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before
focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
</item 16>

<item 17>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 17>

<item 18>
Jimmy John's
Jimmy John's Franchise, LLC Type Privately held company Founded 1983; 34 years ago (1983) Founder Jimmy John Liautaud Headquarters Champaign, Illinois, United
States Number of locations 2,630 (December 2016) Key people James North (CEO) Owner Jimmy John Liautaud, Roark Capital Group Website jimmyjohns.com
</item 18>

<item 19>
Robert Herman
Robert Herman (August 29, 1914 – February 13, 1997) was a United States scientist, best known for his work with Ralph Alpher in 1948-50, on estimating the
temperature of cosmic microwave background radiation from the Big Bang explosion.
</item 19>

<item 20>
Theater Television Network
The Theater Television Network was an early American television network founded in 1951. The network was not a traditional 1950s television network: unlike the
other TV networks that operated at that time, Theater Network programs were not broadcast into homes; instead, they aired at participating movie theaters.
</item 20>

<item 21>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 21>

<item 22>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 22>

<item 23>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 23>

<item 24>
The Dukes of Hazzard
The Dukes of Hazzard: Hazzard in Hollywood The Dukes of Hazzard (film) The Dukes of Hazzard: The Beginning Related shows Moonrunners (movie) Enos External links
Website www.warnervideo.com/dukesofhazzarddvd/
</item 24>

<item 25>
Pizza Man
Pizza Man is a 1991 comedy film starring Bill Maher and Annabelle Gurwitch; written and directed by J.F. Lawton who was credited in the film as J.D. Athens. The
film received a PG-13 rating by the MPAA.
</item 25>

<item 26>
American Bandstand
"American Bandstand" premiered locally in late March 1950 as Bandstand on Philadelphia television station WFIL-TV Channel 6 (now WPVI-TV), as a replacement for
a weekday movie that had shown predominantly British films. Hosted by Bob Horn as a television adjunct to his radio show of the same name on WFIL radio,
"Bandstand" mainly featured short musical films produced by Snader Telescriptions and Official Films, with occasional studio guests. This incarnation was an
early predecessor of sorts of the music video shows that became popular in the 1980s, featuring films that are themselves the ancestors of music videos.
</item 26>

<item 27>
SModcast Pictures
SModcast Pictures is an American film distribution company and a film and television production company founded by Kevin Smith in 2011. Kevin Smith announced at
the 2011 Sundance Film Festival that he would release his latest movie "Red State" himself under his own distribution company "SModcast Pictures" by touring the
film instead of having a traditional release.
</item 27>

<item 28>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomers who attended the University of Michigan, reuniting after 15 years
when their friend Alex commits suicide. Kevin Costner was cast as Alex, but all scenes showing his face were cut. It was filmed in Beaufort, South Carolina.
</item 28>

<item 29>
Veoh
Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and
user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
</item 29>

<item 30>
Conan the Barbarian (1982 film)
Ideas for a Conan film were proposed as early as 1970; Pressman and associate producer Edward Summer began a concerted effort to get the film made in 1975. It
took them two years to obtain the film rights, after which they recruited Schwarzenegger for the lead role and Oliver Stone to draft a script. Pressman lacked
capital for the endeavor, and in 1979, after having his proposals for investments rejected by the major studios, he sold the project to Dino De Laurentiis.
Milius was appointed as director and he rewrote Stone's script. The final screenplay integrated scenes from Howard's stories and from films such as Kwaidan and
Seven Samurai. Filming took place in Spain over five months in the regions around Madrid and Almería. The sets, designed by Ron Cobb, were based on Dark Age
cultures and Frank Frazetta's paintings of Conan. Milius eschewed optical effects, preferring to realize his ideas with mechanical constructs and optical
illusions.
</item 30>

<item 31>
Hallmark Movies & Mysteries
Hallmark Movies & Mysteries Launched January 20, 2004; 14 years ago (2004 - 01 - 20) Owned by Crown Media Holdings Picture format 1080i (HDTV) (HD feed
downgraded to letterboxed 480i for SDTVs) Country United States Language English Broadcast area Nationwide Headquarters Studio City, Los Angeles, California
Formerly called Hallmark Movie Channel (2004 -- 2014) Sister channel (s) Hallmark Channel Hallmark Drama Website Official website Availability Satellite DirecTV
565 (HD) Dish Network 187 (HD / SD) 9444 (HD) Cable Available on many cable systems check local listings IPTV Verizon FiOS 739 (HD) 239 (SD) AT&T U-verse 1366
(HD) 366 (SD) Sling TV Internet Protocol television PlayStation Vue Internet Protocol television
</item 31>

<item 32>
Willy Wonka & the Chocolate Factory
Willy Wonka & the Chocolate Factory Theatrical release poster Directed by Mel Stuart Produced by Stan Margulies David L. Wolper Screenplay by Roald Dahl Based
on Charlie and the Chocolate Factory by Roald Dahl Starring Gene Wilder Jack Albertson Peter Ostrum Roy Kinnear Julie Dawn Cole Leonard Stone Denise Nickerson
Dodo Denney Paris Themmen Music by Leslie Bricusse Anthony Newley Walter Scharf Cinematography Arthur Ibbetson Edited by David Saxon Production company Wolper
Pictures The Quaker Oats Company Distributed by Paramount Pictures Release date June 30, 1971 (1971 - 06 - 30) (United States) Running time 99 minutes Country
United States Language English Budget $3 million Box office $4 million
</item 32>

<item 33>
Holsman Automobile Company
The Holsman Automobile Company was an early United States automobile manufacturer in Chicago, Illinois, between 1901 and 1910. Founded by Henry K. Holsman, the
company produced a high wheeler automobile.
</item 33>

<item 34>
The Cracker Factory
The Cracker Factory is an American television movie directed by Burt Brinckerhoff. The teleplay by Richard Shapiro is based on the best-selling 1977 novel by
Joyce Rebeta-Burditt. The film was broadcast by ABC on March 16, 1979.
</item 34>

<item 35>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 35>

<item 36>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 36>

<item 37>
When Harry Met Sally...
Columbia Pictures released When Harry Met Sally... in select cities, letting word of mouth generate interest, before gradually expanding distribution. The film
grossed $92.8 million in North America. Ephron received a British Academy Film Award, an Oscar nomination, and a Writers Guild of America Award nomination for
her screenplay. The film is ranked 23rd on AFI's 100 Years... 100 Laughs list of the top comedy films in American cinema and number 60 on Bravo's "100 Funniest
Movies". In early 2004, the film was adapted for the stage in a production starring Luke Perry and Alyson Hannigan.
</item 37>

<item 38>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 38>

<item 39>
Mike Medavoy
Morris Mike Medavoy (born January 21, 1941) is an American film producer and executive, co-founder of Orion Pictures (1978), former chairman of TriStar
Pictures, former head of production for United Artists (1974–1978) and current chairman and CEO of Phoenix Pictures.
</item 39>

<item 40>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 40>

<item 41>
Elevating Entertainment Motion Pictures
Founded in 2007 by Grammy nominated, Dove Award winning artist, producer and filmmaker Dave Moody and his son Joshua Moody, the company is focused on producing,
distributing and marketing family-friendly, uplifting, and life-inspiring motion picture entertainment.
</item 41>

<item 42>
Fisher Brothers
Fisher Brothers is a real estate firm in New York City. It was formed by Martin Fisher in 1915, soon joined by his brothers Larry (born 1907), and Zachary (born
1910). The Fisher family has substantial real estate holdings in New York City and elsewhere and are considered one of the "royal families" of New York real
estate, alongside such clans as the Dursts, Roses, Rudins, and Tishmans. The family's fortune was estimated at $800 million in 1988.
</item 42>

<item 43>
Back to the Future (franchise)
The "Back to the Future" franchise is an American science fiction–adventure comedy film series written and directed by Robert Zemeckis, produced by Bob Gale and
Neil Canton for Steven Spielberg's Amblin Entertainment, and distributed by Universal Pictures. The franchise follows the adventures of a high school student,
Marty McFly (Michael J. Fox), and an eccentric scientist, Dr. Emmett L. Brown (Christopher Lloyd), as they use a DeLorean time machine to time travel to
different periods in the history of Hill Valley, California.
</item 43>

<item 44>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 44>

<item 45>
Heap Big Chief
Heap Big Chief is a 1919 American short comedy film featuring Harold Lloyd. Previously thought to be a lost film, a print was located at the Cinema Museum in
London in 2018, and the recovered film was first shown to audiences on the second day of the Silent Laughter Weekend on 28 April 2019.
</item 45>

<item 46>
Milio's Sandwiches
Milio's Sandwiches (formerly Big Mike's Super Subs) is a United States restaurant chain that mainly sells submarine sandwiches. The chain was founded in
Madison, Wisconsin by Mike Liautaud. in 1989. The company has 35 locations throughout Wisconsin, Minnesota, and Iowa The company headquarters are located in
Middleton, Wisconsin. Milio's was First Place in Madison Magazine's Best of Madison 2017 for Best Sandwich Spot and has been recognized for its community
involvement.
</item 46>

<item 47>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 47>

<item 48>
Bug (2002 film)
Bug is a 2002 American comedy film, directed by Phil Hay and Matt Manfredi. It was released on February 28, 2002.
</item 48>

<item 49>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 49>

<item 50>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 50>
=== END ITEM id=4983c01829ee8693 ===

=== ITEM id=a4f51c3c72cba4a8 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Nissan, then known as Datsun, introduced larger cars.
  Fact 0.2: Toyota introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 0.3: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, power windows and central locking.
  Fact 0.4: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.6: Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.7: Honda, Toyota and Nissan established luxury divisions (Acura, Lexus and Infiniti, respectively).
  Fact 0.8: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.
Sentence 1: Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
  Fact 1.0: Scion is a discontinued marque of Toyota that started in 2003.
  Fact 1.1: Scion was designed as an extension of Toyota's efforts to appeal towards younger customers.
  Fact 1.2: The Scion brand primarily featured sports compact vehicles.
  Fact 1.3: The Scion sports compact vehicles were primarily badge engineered from Toyota's international models.
  Fact 1.4: The Scion brand featured a simplified 'pure price' model.
  Fact 1.5: The Scion brand eschewed trim levels in favor of offering a single trim for each vehicle.
  Fact 1.6: The Scion brand offered a range of factory and aftermarket options for buyers to personalize their vehicle.
  Fact 1.7: The 'Scion' name means the descendant of a family or heir.
  Fact 1.8: The 'Scion' name refers both to the brand's cars and their owners.
  Fact 1.9: The Scion brand first soft launched in the United States at selected Toyota dealers in California in June 2003.
  Fact 1.10: The Scion brand expanded nationwide in the United States by February 2004.
  Fact 1.11: In 2010, Scion expanded into Canada.
  Fact 1.12: To target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
Sentence 2: This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
  Fact 2.0: This race is considered one of Jim Clark's greatest performances in Formula One.
  Fact 2.1: Jim Clark led the race until lap 12, when he picked up a puncture and lost an entire lap.
  Fact 2.2: Jim Clark then spent the next 48 laps recovering through the field.
  Fact 2.3: Jim Clark took the lead on lap 60 and pulled away.
  Fact 2.4: On the final lap, a faulty fuel pump allowed Jack Brabham and Surtees to pass Jim Clark.
  Fact 2.5: Jack Brabham and Surtees finished first and second.
  Fact 2.6: Surtees finished ahead of Jim Clark by less than a car length at the line.
  Fact 2.7: This was the second victory for the Honda F1 team.
  Fact 2.8: This was the last victory for the factory Honda team until Jenson Button won the 2006 Hungarian Grand Prix.
  Fact 2.9: Some fans and journalists still consider this race to be the greatest Grand Prix of all time in terms of race action and excitement.

Retrieved items:
<item 1>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 1>

<item 2>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 2>

<item 3>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 3>

<item 4>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 4>

<item 5>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 5>

<item 6>
Short Scion
The Short S.16 Scion and Scion II were 1930s British two-engine, cantilever monoplanes built by Short Brothers and (under licence) by Pobjoy Airmotors and
Aircraft Ltd. in Rochester, Kent between 1933 and 1937. Altogether 22 Scion/Scion II aircraft were built and they provided useful service to operators working
from small airstrips/water courses in many parts of the globe, including Europe, the Near and Middle East, Sierra Leone, Papua New Guinea and Australia. Many
were impressed into the RAF during the Second World War, providing pilot ferry services, anti-aircraft co-operation and radar calibration duties. Of the
civilian Scions, at least two were still operating in Australia in 1966, one having been re-engined with de Havilland Gipsy Minor engines.
</item 6>

<item 7>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 7>

<item 8>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 8>

<item 9>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 9>

<item 10>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 10>
=== END ITEM id=a4f51c3c72cba4a8 ===

=== ITEM id=3e052bedf0ea06d3 ===
Gold sentences and facts:
Sentence 0: The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean. The oceanic trench is associated with a complex transition between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary, which extends west between Cuba and Hispaniola through the Cayman Trench to the coast of Central America. The trench is 800 kilometres (497 mi) long and has a maximum depth of 8,648 metres (28,373 ft) or 5.373 miles at Milwaukee Deep, which is the deepest point in the Atlantic Ocean and the deepest point not in the Pacific Ocean.
  Fact 0.0: The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean.
  Fact 0.1: The Puerto Rico Trench is associated with a complex transition between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary.
  Fact 0.2: The major transform fault zone or plate boundary extends west between Cuba and Hispaniola through the Cayman Trench to the coast of Central America.
  Fact 0.3: The Puerto Rico Trench is 800 kilometres (497 mi) long.
  Fact 0.4: The Puerto Rico Trench has a maximum depth of 8,648 metres (28,373 ft) or 5.373 miles.
  Fact 0.5: The maximum depth of the Puerto Rico Trench is at Milwaukee Deep.
  Fact 0.6: Milwaukee Deep is the deepest point in the Atlantic Ocean.
  Fact 0.7: Milwaukee Deep is the deepest point not in the Pacific Ocean.
Sentence 1: Winchester is a city in and the county seat of Scott County, Illinois, United States. The population was 1,650 at the 2000 census. Winchester is part of the Jacksonville Micropolitan Statistical Area.
  Fact 1.0: Winchester is a city in Scott County, Illinois, United States.
  Fact 1.1: Winchester is the county seat of Scott County, Illinois.
  Fact 1.2: The population of Winchester was 1,650 at the 2000 census.
  Fact 1.3: Winchester is part of the Jacksonville Micropolitan Statistical Area.
Sentence 2: Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not settled until 1893, when their dispute was brought to the U.S. Supreme Court.
  Fact 2.0: Virginia is the 35th-largest state by area.
  Fact 2.1: Virginia is bordered by Maryland and Washington, D.C. to the north and east.
  Fact 2.2: Virginia is bordered by the Atlantic Ocean to the east.
  Fact 2.3: Virginia is bordered by North Carolina to the south.
  Fact 2.4: Virginia is bordered by Tennessee to the southwest.
  Fact 2.5: Virginia is bordered by Kentucky to the west.
  Fact 2.6: Virginia is bordered by West Virginia to the north and west.
  Fact 2.7: Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River.
  Fact 2.8: The southern border of Virginia is defined as the 36° 30′ parallel north.
  Fact 2.9: Surveyor error led to deviations of as much as three arcminutes in the southern border of Virginia.
  Fact 2.10: The border between Virginia and Tennessee was not settled until 1893.
  Fact 2.11: The Virginia-Tennessee border dispute was brought to the U.S. Supreme Court.
Sentence 3: The Daniel Dean Trial of Scott County, Virginia was a trial that took place in the town of Estiville (Gate City), Virginia in July 1877. What makes this trial unique is that it was the first and only time that an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.
  Fact 3.0: The Daniel Dean Trial was a trial of Scott County, Virginia.
  Fact 3.1: The Daniel Dean Trial took place in the town of Estiville (Gate City), Virginia in July 1877.
  Fact 3.2: The Daniel Dean Trial is unique because it was the first and only time an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.

Retrieved items:
<item 1>
Virginia
Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north
and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the
north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern
border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not
settled until 1893, when their dispute was brought to the U.S. Supreme Court.
</item 1>

<item 2>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 2>

<item 3>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 3>

<item 4>
Winchester, Illinois
Winchester is a city in and the county seat of Scott County, Illinois, United States. The population was 1,650 at the 2000 census. Winchester is part of the
Jacksonville Micropolitan Statistical Area.
</item 4>

<item 5>
Southampton
Southampton (i/saʊθˈæmptən, -hæmptən/) is the largest city in the ceremonial county of Hampshire on the south coast of England, and is situated 75 miles (121
km) south-west of London and 19 miles (31 km) north-west of Portsmouth. Southampton is a major port and the closest city to the New Forest. It lies at the
northernmost point of Southampton Water at the confluence of the River Test and River Itchen, with the River Hamble joining to the south of the urban area. The
city, which is a unitary authority, has an estimated population of 253,651. The city's name is sometimes abbreviated in writing to "So'ton" or "Soton", and a
resident of Southampton is called a Sotonian.
</item 5>

<item 6>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 6>

<item 7>
Puerto Rico Trench
The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean. The oceanic trench is associated with a complex transition
between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary, which extends west between Cuba and Hispaniola
through the Cayman Trench to the coast of Central America. The trench is 800 kilometres (497 mi) long and has a maximum depth of 8,648 metres (28,373 ft) or
5.373 miles at Milwaukee Deep, which is the deepest point in the Atlantic Ocean and the deepest point not in the Pacific Ocean.
</item 7>

<item 8>
South Channel
South Channel is a small channel in the United States located in Massachusetts Bay near Boston, Massachusetts. It runs alongside Devils Back and Aldridge Ledge
from northeast of Ram Head to the western coast of Commissioners Ledge.
</item 8>

<item 9>
List of extreme points of the United States
Utqiaġvik, Alaska 71 ° 17 ′ 44 ''N 156 ° 45 ′ 59'' W ﻿ / ﻿ 71.29556 ° N 156.76639 ° W ﻿ / 71.29556; - 156.76639 ﻿ (Barrow) -- northernmost incorporated place in
all U.S. territory, population about 4,000
</item 9>

<item 10>
Lake District
It is located entirely within the county of Cumbria, and all the land in England higher than 3,000 feet (910 m) above sea level lies within the National Park,
including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, respectively Wast Water and
Windermere.
</item 10>
=== END ITEM id=3e052bedf0ea06d3 ===

=== ITEM id=de6bb8bbd9ed6a61 ===
Gold sentences and facts:
Sentence 0: In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The Carolina Hurricanes NHL hockey team is also located in the city.
  Fact 0.0: In Raleigh many tourists visit the Capital.
  Fact 0.1: In Raleigh many tourists visit the African American Cultural Complex.
  Fact 0.2: In Raleigh many tourists visit the Contemporary Art Museum of Raleigh.
  Fact 0.3: In Raleigh many tourists visit the Gregg Museum of Art & Design at NCSU.
  Fact 0.4: In Raleigh many tourists visit Haywood Hall House & Gardens.
  Fact 0.5: In Raleigh many tourists visit Marbles Kids Museum.
  Fact 0.6: In Raleigh many tourists visit the North Carolina Museum of Art.
  Fact 0.7: In Raleigh many tourists visit the North Carolina Museum of History.
  Fact 0.8: In Raleigh many tourists visit the North Carolina Museum of Natural Sciences.
  Fact 0.9: In Raleigh many tourists visit the North Carolina Sports Hall of Fame.
  Fact 0.10: In Raleigh many tourists visit the Raleigh City Museum.
  Fact 0.11: In Raleigh many tourists visit the J. C. Raulston Arboretum.
  Fact 0.12: In Raleigh many tourists visit the Joel Lane House.
  Fact 0.13: In Raleigh many tourists visit the Mordecai House.
  Fact 0.14: In Raleigh many tourists visit Montfort Hall.
  Fact 0.15: In Raleigh many tourists visit the Pope House Museum.
  Fact 0.16: The Carolina Hurricanes NHL hockey team is located in Raleigh.
Sentence 1: The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few days afterwards, with the Stanley Cup Finals held in early June.
  Fact 1.0: The 2018–19 NHL season will be the 102nd season of operation of the National Hockey League.
  Fact 1.1: The 2018–19 NHL season will be the 101st season of play of the National Hockey League.
  Fact 1.2: 31 teams will compete in the 2018–19 NHL season.
  Fact 1.3: The 2018–19 NHL regular season will be an 82-game regular season.
  Fact 1.4: The 2018–19 NHL regular season is scheduled to begin on October 3, 2018.
  Fact 1.5: The 2018–19 NHL regular season is scheduled to end on April 6, 2019.
  Fact 1.6: The 2019 Stanley Cup playoffs will begin a few days after the 2018–19 regular season ends.
  Fact 1.7: The 2019 Stanley Cup Finals are held in early June.

Retrieved items:
<item 1>
2018–19 NHL season
The 2018 -- 19 NHL season will be the 102nd season of operation (101st season of play) of the National Hockey League. 31 teams will be competing in an 82 - game
regular season. The regular season is scheduled to begin on October 3, 2018, and will end on April 6, 2019. The 2019 Stanley Cup playoffs will then begin a few
days afterwards, with the Stanley Cup Finals held in early June.
</item 1>

<item 2>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 2>

<item 3>
2017 NFL season
The 2017 regular season's 256 games will be played over a 17 - week schedule which began on September 7. Each of the league's 32 teams plays a 16 - game
schedule, with one bye week for each team. The slate also features games on Monday nights. There are games played on Thursday, including the National Football
League Kickoff game in prime time on September 7 and games on Thanksgiving Day. The regular season will conclude with a full slate of 16 games on Sunday,
December 31, all of which will be intra -- division matchups, as it has been since 2010.
</item 3>

<item 4>
Brett Pesce
Brett Pesce (born November 15, 1994) is an American professional ice hockey defenseman currently playing for the Carolina Hurricanes of the National Hockey
League (NHL). He was drafted 66th overall by the Hurricanes in the 2013 NHL Entry Draft.
</item 4>

<item 5>
Danny Biega
Danny Biega (born September 29, 1991) is a Canadian ice hockey defenceman who is currently an unrestricted free agent. He most recently played for the Carolina
Hurricanes of the National Hockey League (NHL). He was selected by the Hurricanes in the third round (67th overall) of the 2010 NHL Entry Draft. His brother is
Alex Biega of the Vancouver Canucks.
</item 5>

<item 6>
Original Six
Part of a series on the History of the NHL National Hockey League Founding (1917 -- 1942) Original Six (1942 -- 1967) Expansion era (1967 -- 1992) Modern era
(1992 -- present) Ice hockey portal
</item 6>

<item 7>
Opening Day
Opening Day is the day on which professional baseball leagues begin their regular season. For Major League Baseball and most of the minor leagues, this day
typically falls during the first week of April.
</item 7>

<item 8>
2018 NFL season
The 2018 NFL season is the 99th season of the National Football League (NFL). The season began on September 6, 2018 with the NFL Kickoff Game with the defending
Super Bowl LII champion Philadelphia Eagles defeating the Atlanta Falcons 18 -- 12. The season will conclude with Super Bowl LIII, the league's championship
game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 8>

<item 9>
NHL on ABC
The NHL on ABC is the branding formerly used for broadcasts of National Hockey League (NHL) games televised on the American Broadcasting Company (ABC) in the
United States. The network first broadcast NHL games during the 1992–93 season under a time-buy agreement with ESPN; ABC resumed regular season game telecasts
on February 6, 2000, as part of a joint contract with ESPN that also gave ABC the rights to select games from each round of the Stanley Cup playoffs.
</item 9>

<item 10>
Alexander Salák
On May 29, 2009, Alexander Salák was signed by the Florida Panthers of the NHL. He was assigned to their AHL farm team, the Rochester Americans after training
camp. He was recalled by the Panthers and made his NHL debut on October 9, 2009 in a relief role in a game against the Carolina Hurricanes. On August 13, 2010,
Alexander Salák was loaned to Färjestad BK of the Swedish Elite League for the 2010-11 season.
</item 10>

<item 11>
National Hockey League
The National Hockey League (NHL; French: Ligue nationale de hockey -- LNH) is a professional ice hockey league in North America, currently comprising 31 teams:
24 in the United States and 7 in Canada. The NHL is considered to be the premier professional ice hockey league in the world, and one of the major professional
sports leagues in the United States and Canada. The Stanley Cup, the oldest professional sports trophy in North America, is awarded annually to the league
playoff champion at the end of each season.
</item 11>

<item 12>
Atlanta Falcons
The Falcons moved into their new home, the Mercedes - Benz Stadium, this season. Their first game ever played at the new stadium was a preseason loss to the
Arizona Cardinals. The first regular season game at the new stadium was a rematch of the 2016 -- 17 NFC Championship, with Atlanta defeating Green Bay 34 -- 23.
Their first loss of the season was a 23 -- 17 home defeat to the Buffalo Bills in week 4. The team returned to the playoffs with a 10 - 6 record (albeit with a
third - place finish in the NFC South). The Falcons defeated the Los Angeles Rams 26 - 13 in the Wild Card round, but their 2017 season came to an end a week
later in the Divisional Playoff round at the hands of the eventual Super Bowl champion Philadelphia Eagles 15 - 10.
</item 12>

<item 13>
1957–58 AHL season
The 1957–58 AHL season was the 22nd season of the American Hockey League. Six teams each played 70 games in their schedules. The Hershey Bears finished first
overall in the regular season, and won their second Calder Cup championship.
</item 13>

<item 14>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 14>

<item 15>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Top seed Houston Rockets Top scorer James Harden (Houston) Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 15>

<item 16>
2000–01 WPHL season
The 2000-01 Western Professional Hockey League season was the fifth and final season of the Western Professional Hockey League, a North American minor pro
league. 14 teams participated in the regular season, and the Bossier-Shreveport Mudbugs were the league champions.
</item 16>

<item 17>
Charlotte 49ers
The Charlotte 49ers represent the NCAA Division I sports teams of the University of North Carolina at Charlotte. A founding member of Conference USA (C-USA),
Charlotte rejoined the conference in 2013 after spending eight years as a member of the Atlantic 10 Conference. Previously, Charlotte was a charter member of
the Sun Belt Conference and was a member of the Metro Conference.
</item 17>

<item 18>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 18>

<item 19>
Washington Capitals
The Washington Capitals are a professional ice hockey team based in Washington, D.C. They are members of the Metropolitan Division of the Eastern Conference of
the National Hockey League (NHL). The Capitals are owned by Monumental Sports & Entertainment, headed by Ted Leonsis. From 1974 to 1997 the Capitals played
their home games at the Capital Centre, in Landover, Maryland (a suburb of Washington, D.C.). In 1997 the team moved to the arena now called Capital One Arena,
their present home arena in Washington, D.C.
</item 19>

<item 20>
2017–18 NBA season
The 2017 -- 18 NBA season will be the 72nd season of the National Basketball Association (NBA). The regular season will begin on October 17, 2017, earlier than
previous seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosting a game
against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played
on February 18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14,
2018.
</item 20>

<item 21>
Brock McGinn
Brock McGinn (born February 2, 1994) is a Canadian professional ice hockey forward currently playing for the Carolina Hurricanes of the National Hockey League
(NHL). He was drafted 47th overall by the Hurricanes in the 2012 NHL Entry Draft.
</item 21>

<item 22>
1942–43 AHL season
The 1942–43 AHL season was the seventh season of the American Hockey League. Seven teams played 56 games each in the schedule, while an eighth team, the New
Haven Eagles ceased operations 32 games into the season, in January 1943. The Buffalo Bisons won the F. G. "Teddy" Oke Trophy as the Western Division champions,
and their first Calder Cup as league champions.
</item 22>

<item 23>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set begin on September 6, 2018 with the NFL Kickoff Game,
likely to be hosted by the defending Super Bowl LII champion. The season will conclude with Super Bowl LIII, the league's championship game, on February 3, 2019
at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 23>

<item 24>
2017 Arena Football League season
The 2017 Arena Football League season is the 30th season in the history of the Arena Football League (AFL). Prior to the start of the season, the league
contracted to five teams. The 14 - game regular season began on April 7, 2017, when the two new teams, the Baltimore Brigade and the Washington Valor, faced off
in the Verizon Center, and ended on August 5, 2017, when the Tampa Bay Storm lost against the Philadelphia Soul.
</item 24>

<item 25>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game, to
be hosted by the defending Super Bowl LII champion Philadelphia Eagles. The season will conclude with Super Bowl LIII, the league's championship game, on
February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 25>

<item 26>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 runners - up Cleveland Cavaliers hosted a game against the
Boston Celtics at Quicken Loans Arena in Cleveland, Ohio. Christmas games will be played on December 25. The 2018 NBA All - Star Game will be played on February
18, 2018, at the Staples Center in Los Angeles, California. The regular season will end on April 11, 2018 and the playoffs will begin on April 14, 2018.
</item 26>

<item 27>
Adam Burt
Burt played four seasons for the Ontario Hockey League's North Bay Centennials before joining the Whalers organization. He made his NHL debut for Hartford in
the 1988–89 season, and he remained with the franchise through its transformation into the Carolina Hurricanes in 1997. Burt parted ways with the Hurricanes on
March 6, 1999, when he was traded to the Philadelphia Flyers in exchange for Andrei Kovalenko. Burt played his final NHL season with the Atlanta Thrashers in
2000–01.
</item 27>

<item 28>
2016 Atlantic hurricane season
The 2016 Atlantic hurricane season was the first above - average and costliest hurricane season since 2012. The season officially started on June 1 and ended on
November 30, though the first storm, Hurricane Alex which formed in the Northeastern Atlantic, developed on January 12, being the first hurricane to develop in
January since 1938. The final storm, Otto, crossed into the Eastern Pacific on November 25, a few days before the official end. Following Alex, Tropical Storm
Bonnie brought flooding to South Carolina and portions of North Carolina. Tropical Storm Colin in early June brought minor flooding and wind damage to parts of
the Southeastern United States, especially Florida. Hurricane Earl left 94 fatalities in the Dominican Republic and Mexico, 81 of which occurred in the latter.
In early September, Hurricane Hermine, the first hurricane to make landfall in Florida since Hurricane Wilma in 2005, brought extensive coastal flooding damage
especially to the Forgotten and Nature coasts of Florida. Hermine was responsible for five fatalities and about $550 million (2016 USD) in damage.
</item 28>

<item 29>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 29>

<item 30>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 30>

<item 31>
List of Canada hurricanes
October 29 -- 30, 2012: Hurricane Sandy crossed into Canada on October 29 through to early October 30, bringing heavy rain, high winds, and in some places,
snow, to Ontario, Quebec and the Maritimes.
</item 31>

<item 32>
2017–18 NBA season
The 2017 -- 18 NBA season is the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018.
</item 32>

<item 33>
Season structure of the NHL
The season structure of the National Hockey League (NHL) is divided into the regular season and the Stanley Cup playoffs. In the regular season, which generally
runs from early October through early April, teams play 82 games which determine their standings. The three highest - placed teams in each division and two wild
card teams per conference enter the playoff elimination tournament to determine the Stanley Cup champion.
</item 33>

<item 34>
2017 NHL Entry Draft
The New Jersey Devils, Philadelphia Flyers, and Dallas Stars won the draft lotteries that took place on April 29, 2017, giving them the first, second and third
picks overall. New Jersey moved up four spots to earn the first selection, while Philadelphia and Dallas moved up from the thirteenth and eighth spots,
respectively. In the process, the Colorado Avalanche, Vancouver Canucks, Vegas Golden Knights, and Arizona Coyotes were each knocked down three places from
first, second, third and fourth overall, respectively, while the Buffalo Sabres and Detroit Red Wings dropped two spots and the Florida Panthers, Los Angeles
Kings, Carolina Hurricanes, and Winnipeg Jets each dropped one place.
</item 34>

<item 35>
Arena Football League
The practice of playing one or two preseason exhibition games by each team before the start of the regular season was discontinued when the NBC contract was
initiated, and the regular season was extended from 14 games, the length that it had been since 1996, to 16 from 2001 to 2010, and since 2016. From 2011 to
2015, the regular season league expanded to 18 games, with each team having two bye weeks and the option of two preseason games.
</item 35>

<item 36>
Bryan Bickell
Bryan Bickell (born March 9, 1986) is a Canadian retired professional ice hockey player who played for the Chicago Blackhawks and the Carolina Hurricanes of the
National Hockey League (NHL). He won the Stanley Cup with the Chicago Blackhawks in 2013 and 2015, and played in four early playoff games during the team's run
to the 2010 Stanley Cup championship. Bickell spent nearly 10 years with the Blackhawks organization before being traded to the Hurricanes before the season. He
was diagnosed with multiple sclerosis later that year and retired from playing hockey at the end of the season.
</item 36>

<item 37>
Nolan Pratt
Nolan Pratt was selected in the 5th round, 115th overall, in the 1993 NHL Entry Draft by the Hartford Whalers from the Portland Winter Hawks of the Western
Hockey League. Pratt made his NHL debut in the 1996–97 season with the Hartford Whalers, in the last year of the franchise. Pratt would then move with the team
to the Carolina Hurricanes.
</item 37>

<item 38>
2017 CFL season
2017 CFL season Regular season Duration June 22, 2017 -- November 4, 2017 Playoffs Start date November 12, 2017 East Champions Toronto Argonauts 2017 - 11 - 19
West Champions Calgary Stampeders 2017 - 11 - 19 105th Grey Cup Date November 26, 2017 Site TD Place Stadium, Ottawa Champions Toronto Argonauts 2016 ← CFL
seasons → 2018
</item 38>

<item 39>
2018 NFL season
The 2018 NFL season will be the 99th season of the National Football League (NFL). The season is set to begin on September 6, 2018 with the NFL Kickoff Game
with the defending Super Bowl LII champion Philadelphia Eagles hosting the Atlanta Falcons. The season will conclude with Super Bowl LIII, the league's
championship game, on February 3, 2019 at Mercedes - Benz Stadium in Atlanta, Georgia.
</item 39>

<item 40>
2017–18 NBA season
The 2017 -- 18 NBA season was the 72nd season of the National Basketball Association (NBA). The regular season began on October 17, 2017, earlier than previous
seasons to reduce the number of ``back - to - back ''games teams are scheduled to play, with the 2017 Eastern Conference champion (and Finals runner -- up)
Cleveland Cavaliers hosting a game against the Boston Celtics at Quicken Loans Arena in Cleveland, Ohio Christmas games were played on December 25, 2017. The
2018 NBA All - Star Game was played on February 18, 2018, at the Staples Center in Los Angeles, California. LeBron James of the Cleveland Cavaliers was named
the All - Star Game Most Valuable Player. The regular season ended on April 11, 2018 and the playoffs began on April 14, 2018 and ends on June 17, 2018
</item 40>

<item 41>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 41>

<item 42>
Canadian Football League
The Canadian Football League (CFL; French: Ligue canadienne de football, LCF) is a professional sports league in Canada. The CFL is the highest level of
competition in Canadian football. Its nine teams, which are located in nine separate cities, are divided into two divisions: the East Division, with four teams,
and the West Division with five teams.
</item 42>

<item 43>
NFL regular season
From 1961 through 1977, the NFL schedule consisted of fourteen regular season games played over fourteen weeks, except in 1966. Opening weekend typically was
the weekend after Labor Day, or rarely two weekends after Labor Day. Teams played six or seven exhibition games. In 1966 (and 1960), the NFL had an odd number
of franchises, so one team was idle each week. In 1978, the league changed the schedule to include sixteen regular season games and four exhibition games. From
1978 through 1989, the sixteen games were played over sixteen weeks.
</item 43>

<item 44>
Nathan Gerbe
Nathan David Gerbe (born July 24, 1987) is an American professional ice hockey player currently playing for the Cleveland Monsters of the American Hockey League
(AHL) while under contract to the Columbus Blue Jackets of the National Hockey League (NHL). He previously played with Genève - Servette HC of the National
League (NL) and for the Carolina Hurricanes and the Buffalo Sabres in the National Hockey League (NHL). At only 5 feet and 4 inches, he is the shortest player
in the NHL.
</item 44>

<item 45>
Major League Baseball schedule
The Major League Baseball (MLB) season schedule consists of 162 games for each of the 30 teams in the American League (AL) and National League (NL), played over
approximately six months -- a total of 2,430 games, plus the postseason. The regular season runs from late March / early April to late September / early
October, followed by the postseason which can run to early November. The season begins with the official Opening Day, and, as of 2018, runs 261⁄2 weeks through
the last Sunday of September or first Sunday of October. One or more International Opener games may be scheduled outside the United States before the official
Opening Day. It is possible for a given team to play a maximum of 20 games in the postseason in a given year, provided the team is a wild card and advances to
each of the Division Series, Championship Series, and World Series with each series going the distance (5 games in the Division Series, 7 games in the League
Championship Series / World Series).
</item 45>

<item 46>
2005–06 SPHL season
The 2005–06 Southern Professional Hockey League season was the second season of the Southern Professional Hockey League. The regular season began October 21,
2005, and ended April 12, 2006, after a 56-game regular season and a six-team playoff. The Knoxville Ice Bears won their first SPHL championship.
</item 46>

<item 47>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 47>

<item 48>
North Carolina
North Carolina is home to three major league sports franchises: the Carolina Panthers of the National Football League and the Charlotte Hornets of the National
Basketball Association are based in Charlotte, while the Raleigh-based Carolina Hurricanes play in the National Hockey League. The Panthers and Hurricanes are
the only two major professional sports teams that have the same geographical designation while playing in different metropolitan areas. The Hurricanes are the
only major professional team from North Carolina to have won a league championship, having captured the Stanley Cup in 2006. North Carolina is also home to
Charlotte Hounds of the Major League Lacrosse.
</item 48>

<item 49>
North Carolina
In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood
Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North
Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The
Carolina Hurricanes NHL hockey team is also located in the city.
</item 49>

<item 50>
2017–18 NBA season
2017 -- 18 NBA season League National Basketball Association Sport Basketball Duration October 17, 2017 -- April 11, 2018 April 14 -- May 28, 2018 (Playoffs)
May 31 -- June 17, 2018 (Finals) Number of games 82 Number of teams 30 TV partner (s) ABC, TNT, ESPN, NBA TV Draft Top draft pick Markelle Fultz Picked by
Philadelphia 76ers Regular season Playoffs Finals NBA seasons ← 2016 -- 17 2018 -- 19 →
</item 50>
=== END ITEM id=de6bb8bbd9ed6a61 ===
