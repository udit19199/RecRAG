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

=== ITEM id=f0f3f4a3f51016b5 ===
Gold sentences and facts:
Sentence 0: Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc. Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001 Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
  Fact 0.0: Randy Conrads attended Oregon State University.
  Fact 0.1: Randy Conrads graduated from Oregon State University in 1972 with a bachelor's degree in industrial engineering.
  Fact 0.2: Before founding Classmates Online, Inc., Conrads worked for Boeing for twenty-one years.
  Fact 0.3: Classmates.com became a very popular website.
  Fact 0.4: Conrads received many honors, including eBusiness Report's 2001 Entrepreneur of the Year.
  Fact 0.5: After he left Classmates Online, Inc., Conrads co-founded RedWeek.com.
  Fact 0.6: Conrads continues to work for RedWeek.com.
Sentence 1: Benny Beaver is the official mascot of Oregon State University and winner of the 2011 Capital One Mascot of the Year write - in campaign. The exact date of when the name was first used as the university's mascot is not known, but photographs in the school's yearbook document its use as early as the 1940s.
  Fact 1.0: Benny Beaver is the official mascot of Oregon State University.
  Fact 1.1: Benny Beaver is the winner of the 2011 Capital One Mascot of the Year write-in campaign.
  Fact 1.2: The exact date when the name was first used as the university's mascot is not known.
  Fact 1.3: Photographs in the school's yearbook document use of the name as early as the 1940s.

Retrieved items:
<item 1>
Alma Mater (Illinois sculpture)
The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a
mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and
Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for
student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to
the university for restoration in 2012 and was returned to its site in the spring of 2014.
</item 1>

<item 2>
Benny Beaver
Benny Beaver is the official mascot of Oregon State University and winner of the 2011 Capital One Mascot of the Year write - in campaign. The exact date of when
the name was first used as the university's mascot is not known, but photographs in the school's yearbook document its use as early as the 1940s.
</item 2>

<item 3>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 3>

<item 4>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 4>

<item 5>
Billiken
Today, the Billiken is the official mascot of Saint Louis University and St. Louis University High School, both Jesuit institutions located in St. Louis. The
Billiken is also the official mascot of the Royal Order of Jesters, an invitation only Shriner group, affiliated with Freemasonry. The Billiken also became the
namesake of Billiken Shokai, the Japanese toy & model manufacturing company (established 1976).
</item 5>

<item 6>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 6>

<item 7>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 7>

<item 8>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 8>

<item 9>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 9>

<item 10>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 10>
=== END ITEM id=f0f3f4a3f51016b5 ===

=== ITEM id=bb75a0bb1c5e6cbd ===
Gold sentences and facts:
Sentence 0: A series of new editors-in-chief oversaw the company during another slow time for the industry. Once again, Marvel attempted to diversify, and with the updating of the Comics Code achieved moderate to strong success with titles themed to horror (The Tomb of Dracula), martial arts, (Shang-Chi: Master of Kung Fu), sword-and-sorcery (Conan the Barbarian, Red Sonja), satire (Howard the Duck) and science fiction (2001: A Space Odyssey, "Killraven" in Amazing Adventures, Battlestar Galactica, Star Trek, and, late in the decade, the long-running Star Wars series). Some of these were published in larger-format black and white magazines, under its Curtis Magazines imprint. Marvel was able to capitalize on its successful superhero comics of the previous decade by acquiring a new newsstand distributor and greatly expanding its comics line. Marvel pulled ahead of rival DC Comics in 1972, during a time when the price and format of the standard newsstand comic were in flux. Goodman increased the price and size of Marvel's November 1971 cover-dated comics from 15 cents for 36 pages total to 25 cents for 52 pages. DC followed suit, but Marvel the following month dropped its comics to 20 cents for 36 pages, offering a lower-priced product with a higher distributor discount.
  Fact 0.0: A series of new editors-in-chief oversaw Marvel during another slow time for the industry.
  Fact 0.1: Marvel attempted to diversify once again.
  Fact 0.2: With the updating of the Comics Code, Marvel achieved moderate to strong success with titles themed to horror (The Tomb of Dracula).
  Fact 0.3: Marvel achieved moderate to strong success with martial arts titles (Shang-Chi: Master of Kung Fu).
  Fact 0.4: Marvel achieved moderate to strong success with sword-and-sorcery titles (Conan the Barbarian, Red Sonja).
  Fact 0.5: Marvel achieved moderate to strong success with satire (Howard the Duck).
  Fact 0.6: Marvel achieved moderate to strong success with science fiction titles (2001: A Space Odyssey).
  Fact 0.7: Marvel achieved moderate to strong success with science fiction titles ('Killraven' in Amazing Adventures).
  Fact 0.8: Marvel achieved moderate to strong success with science fiction titles (Battlestar Galactica).
  Fact 0.9: Marvel achieved moderate to strong success with science fiction titles (Star Trek).
  Fact 0.10: Late in the decade, Marvel achieved moderate to strong success with the long-running Star Wars series.
  Fact 0.11: Some of these titles were published in larger-format black and white magazines under the Curtis Magazines imprint.
  Fact 0.12: Marvel capitalized on its successful superhero comics of the previous decade by acquiring a new newsstand distributor.
  Fact 0.13: Marvel greatly expanded its comics line.
  Fact 0.14: Marvel pulled ahead of rival DC Comics in 1972.
  Fact 0.15: This was during a time when the price and format of the standard newsstand comic were in flux.
  Fact 0.16: Goodman increased the price and size of Marvel's November 1971 cover-dated comics from 15 cents for 36 pages total to 25 cents for 52 pages.
  Fact 0.17: DC followed suit with the price and size increase.
  Fact 0.18: Marvel the following month dropped its comics to 20 cents for 36 pages.
  Fact 0.19: Marvel's lower-priced comics offered a higher distributor discount.
Sentence 1: Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
  Fact 1.0: Howard the Duck is a 1986 American comic science fiction film.
  Fact 1.1: Howard the Duck was directed by Willard Huyck.
  Fact 1.2: Howard the Duck stars Lea Thompson, Jeffrey Jones, and Tim Robbins.
  Fact 1.3: Howard the Duck is based on the Marvel comic book of the same title.
  Fact 1.4: Howard the Duck was produced by Gloria Katz.
  Fact 1.5: Howard the Duck was written by Willard Huyck and Gloria Katz.
  Fact 1.6: George Lucas was executive producer of Howard the Duck.
  Fact 1.7: The Howard the Duck screenplay was originally intended to be an animated film.
  Fact 1.8: The Howard the Duck film adaptation became live-action because of a contractual obligation.
  Fact 1.9: Several TV adaptations of Marvel characters had aired during the preceding 21 years.
  Fact 1.10: Howard the Duck was the first theatrically released feature film of Marvel characters.
  Fact 1.11: Howard the Duck came after the serial Captain America.

Retrieved items:
<item 1>
Comet in Moominland
Comet in Moominland (Swedish: "Kometjakten" / "Mumintrollet på kometjakt" / "Kometen kommer") is the second in Finnish author Tove Jansson's series of Moomin
books. Published in 1946, it marks the first appearance of several main characters, such as Snufkin and the Snork Maiden.
</item 1>

<item 2>
Spider-Man (1967 TV series)
Spider - Man is an animated television series in the superhero fiction genre. It was the original animated TV series based on the Spider - Man comic book series
created by writer Stan Lee and designed by artist Steve Ditko, and was jointly produced in Canada (voice acting) and the United States (animation). The first
two seasons aired on the ABC television network, and the third was distributed in syndication. Grantray - Lawrence Animation produced the first season, and
seasons two and three were produced by Krantz Films in New York City. The show starred Paul Soles as Peter Parker (Spider - Man). The series ran from September
9, 1967, to June 14, 1970.
</item 2>

<item 3>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 3>

<item 4>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 4>

<item 5>
Marvel Comics
A series of new editors-in-chief oversaw the company during another slow time for the industry. Once again, Marvel attempted to diversify, and with the updating
of the Comics Code achieved moderate to strong success with titles themed to horror (The Tomb of Dracula), martial arts, (Shang-Chi: Master of Kung Fu),
sword-and-sorcery (Conan the Barbarian, Red Sonja), satire (Howard the Duck) and science fiction (2001: A Space Odyssey, "Killraven" in Amazing Adventures,
Battlestar Galactica, Star Trek, and, late in the decade, the long-running Star Wars series). Some of these were published in larger-format black and white
magazines, under its Curtis Magazines imprint. Marvel was able to capitalize on its successful superhero comics of the previous decade by acquiring a new
newsstand distributor and greatly expanding its comics line. Marvel pulled ahead of rival DC Comics in 1972, during a time when the price and format of the
standard newsstand comic were in flux.
</item 5>

<item 6>
The Dukes of Hazzard
The Dukes of Hazzard is an American action - comedy television series that aired on CBS from January 26, 1979, to February 8, 1985. The show aired for a total
of 147 episodes spanning seven seasons. The series was inspired by the 1975 film Moonrunners, which was also created by Gy Waldron and had many identical or
similar character names and concepts.
</item 6>

<item 7>
Will Friedle
William Alan ``Will ''Friedle (born August 11, 1976) is an American actor and voice actor. He is best known for his comedic roles, most notably the
underachieving elder brother Eric Matthews on the long - running TV sitcom Boy Meets World from 1993 to 2000. More recently, he has voiced a number of animated
characters such as Terry McGinnis / Batman, the title character of Batman Beyond, and Ron Stoppable of Kim Possible. He voices Deadpool in Ultimate Spider - Man
and Star - Lord in the animated version of Guardians of the Galaxy, replacing Chris Cox. He also performed the voices of Doyle in The Secret Saturdays, Lion - O
in the rebooted ThunderCats series, and Blue Beetle on Batman: The Brave and the Bold. One of his most recent roles has been the speaking voice of Bumblebee in
the final episode of Transformers: Prime and the movie Transformers Prime Beast Hunters: Predacons Rising and in the sequel series Transformers: Robots in
Disguise, as well as in Transformers: Rescue Bots.
</item 7>

<item 8>
The Maxx
The Maxx is an American comic book series created by Sam Kieth in 1993 and originally published monthly by Image Comics, then collected in trade paperback by DC
Comic's Wildstorm imprint. Starting in November 2013, it has been republished by IDW with new colors and improved scans of the original artwork by Sam Kieth and
Jim Sinclair. The comic book, starring an eponymous purple hero, spawned an animated series on MTV. The first appearance of The Maxx was in "Primer" #5,
published by .
</item 8>

<item 9>
Sport Goofy in Soccermania
Sport Goofy in Soccermania is an animated television special produced by Walt Disney Feature Animation for The Walt Disney Company. It originally aired May 27,
1987 on NBC. During its television debut it was preceded by a mockumentary showing past Goofy cartoons of him always getting everything wrong, and leading into
the cartoon special where the audience is finally shown a competent, athletic Goofy who is the hero.
</item 9>

<item 10>
The Ugly Duckling
``The Ugly Duckling ''(Danish: Den grimme ælling) is a literary fairy tale by Danish poet and author Hans Christian Andersen (1805 -- 1875). The story tells of
a homely little bird born in a barnyard who suffers abuse from the others around him until, much to his delight (and to the surprise of others), he matures into
a beautiful swan, the most beautiful bird of all. The story is beloved around the world as a tale about personal transformation for the better.`` The Ugly
Duckling'' was first published 11 November 1843, with three other tales by Andersen in Copenhagen, Denmark to great critical acclaim. The tale has been adapted
to various media including opera, musical, and animated film. The tale is completely Andersen's invention and owes no debt to fairy tales or folklore.
</item 10>

<item 11>
Phantom Blot
The Phantom Blot is a fictional character featured in various media by The Walt Disney Company. He is an enemy of Mickey Mouse. He first appeared in the "Mickey
Mouse" comic strip adventure "Mickey Mouse Outwits the Phantom Blot" by Floyd Gottfredson, which was published in the form of daily strips from May 20 to
September 9, 1939.
</item 11>

<item 12>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 12>

<item 13>
Batman Beyond
Batman Beyond (known as Batman of the Future in Latin America, Europe, Asia and Australia) is an American animated television series developed by Bruce Timm,
Paul Dini, and Alan Burnett and produced by Warner Bros. Animation in collaboration with DC Comics as a continuation of the Batman legacy. Depicting a teenaged
Batman in a futuristic Gotham City under the tutelage of an elderly Bruce Wayne, the series began airing on January 10, 1999, and ended its run on December 18,
2002. After 52 episodes spanning three seasons and one direct-to-video , the series was put on hold for the "Justice League" animated series, despite the
network having announced plans for a fourth season.
</item 13>

<item 14>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the mascot of The Walt Disney Company. He was created by Walt Disney and Ub Iwerks at the Walt Disney
Studios in 1928. An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey is one of the world's most recognizable
characters.
</item 14>

<item 15>
Ted Key
Ted Key (born Theodore Keyser; August 25, 1912 – May 3, 2008), was an American cartoonist and writer. He is best known as the creator of the cartoon panel
"Hazel", which was later the basis for a television series of the same name, and also the creator of "Peabody's Improbable History".
</item 15>

<item 16>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 16>

<item 17>
Robin in other media
The Dick Grayson version of Robin made his first appearance during the first season of Batman: The Animated Series (1992 -- 1995), voiced by Loren Lester. He
only made occasional appearances due to Bruce Timm's insistence that Batman worked best as a solo hero as already proven in the first two Burton films. The
second season was known as The Adventures of Batman and Robin, as per orders of the Warner Bros. executives who wished for more frequent appearances of Robin to
be made throughout the season. The Robin costume is identical to Tim Drake's Robin costume from the comics.
</item 17>

<item 18>
The Comedy Company
The Comedy Company was an Australian comedy television series first aired from 16 February 1988 until about 11 November 1990 on Network Ten, Sunday night and
was created and directed by cast member Ian McFadyen, and co directed and produced by Jo Lane. The show largely consisted of sketch comedy in short segments,
much in the tradition of earlier Sketch comedy shows, "The Mavis Bramston Show", "The Naked Vicar Show", "Australia You're Standing In It", and "The
D-Generation". The majority of the filming took place in Melbourne. The show and characters had a significant effect on Australian pop culture, and had a cult
following particularly on Australian youth. The word "bogan" was popularised by "The Comedy Company" character Kylie Mole, portrayed by Mary-Anne Fahey.
</item 18>

<item 19>
Scorpion Swamp
Scorpion Swamp is a single-player adventuring gamebook written by Steve Jackson (the American game designer, as opposed to the series co-creator), illustrated
by Duncan Smith and originally published in 1984 by Puffin Books. It forms part of Steve Jackson and Ian Livingstone's "Fighting Fantasy" series. It is the 8th
in the series in the original Puffin series (). It was the first "Fighting Fantasy" book to be written by an author other than the co-creators of the series.
</item 19>

<item 20>
The Crossovers
The Crossovers is a comic book series created in 2003 by Robert Rodi (writer), Mauricet (penciller #1-6) and Ernie Colón (inker), and published by CrossGen. The
comics are self-referential and multi-genre satire.
</item 20>

<item 21>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with The Invincible Iron Man # 1 (May 1968). The series' indicia gives its copyright
title Iron Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the
character with Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox,
and Thanos in issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel
Comics writers and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 21>

<item 22>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with Iron Man # 1 (May 1968). The series' indicia gives its copyright title Iron
Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the character with
Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox, and Thanos in
issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel Comics writers
and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 22>

<item 23>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 23>

<item 24>
Batman (comic book)
Batman is an ongoing American comic book series featuring the DC Comics hero of the same name. The character first appeared in Detective Comics # 27 (cover
dated May 1939). Batman proved to be so popular that a self - titled ongoing comic book series began publication with a cover date of Spring 1940. It was first
advertised in early April 1940, one month after the first appearance of his new sidekick, Robin, the Boy Wonder.
</item 24>

<item 25>
Robin (character)
Robin is the name of several fictional superheroes appearing in American comic books published by DC Comics. The character was originally created by Bob Kane,
Bill Finger, and Jerry Robinson, to serve as a junior counterpart to the superhero Batman. The character's first incarnation, Dick Grayson, debuted in Detective
Comics # 38 (April 1940). Conceived as a way to attract young readership, Robin garnered overwhelmingly positive critical reception, doubling the sales of the
Batman titles. The early adventures of Robin included Star Spangled Comics # 65 -- 130 (1947 -- 1952), which was the character's first solo feature. Robin made
regular appearances in Batman related comic books and other DC Comics publications from 1940 through the early 1980s until the character set aside the Robin
identity and became the independent superhero Nightwing. The team of Batman and Robin has commonly been referred to as the Caped Crusaders or Dynamic Duo.
</item 25>

<item 26>
List of Adventures in Odyssey characters
John Avery Whittaker, voiced by Hal Smith (1987 -- 1994), Paul Herlinger (1996 -- 2008), and Andre Stojka (2009 -), often known as ``Whit, ''is the main
fictional character of Adventures in Odyssey and the namesake of Odyssey's most famous attraction, Whit's End. He is viewed as a spiritual Christian leader to
the children, and adults also, in Odyssey. He was originally voiced by Hal Smith, but after Smith's death in 1994, the character of Whit left Odyssey to lead an
archaeological mission in Israel for the Universal Press Foundation. Whit returned to Odyssey in 1996; he had been voiced by Paul Herlinger until 2008. Andre
Stojka took the role following Herlinger's retirement. This is the second character voiced by Stojka that was previously voiced by Hal Smith (the first being
Owl from Disney's Winnie the Pooh franchise, with Stojka having voiced the character from 1997 to 2006).
</item 26>

<item 27>
Snooper and Blabber
Snooper and Blabber is one of the sequences from "The Quick Draw McGraw Show". This show was produced by Hanna-Barbera between 1959 and 1962.
</item 27>

<item 28>
Zig & Sharko
The series takes place on a volcanic island and revolves around an eternal war between Zig, a brown hyena, and Sharko, a large, muscular great white shark. The
cause of the war is Marina, a beautiful mermaid with red hair; Sharko is in love with Marina, while Zig wants only to eat her. Zig spends most of his time
trying to capture and eat Marina, and is frequently seen tricking her into lying down on a giant submarine sandwich roll prepared with veggies and condiments.
He concocts more elaborate schemes reminiscent of Wile E. Coyote, but like the coyote's, these are always foiled by Sharko, bad luck, or both, and often result
in his grievous bodily injury. Zig is a native of Africa and arrived at the island as a baby in a shipwreck or plane wreck.
</item 28>

<item 29>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired on
Nickelodeon from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his
various friends in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr.
Lawrence, Jill Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway
voicing the superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 29>

<item 30>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 30>

<item 31>
Marvel Comics
While no other Timely character would achieve the success of these "big three", some notable heroes—many of which continue to appear in modern-day retcon
appearances and flashbacks—include the Whizzer, Miss America, the Destroyer, the original Vision, and the Angel. Timely also published one of humor cartoonist
Basil Wolverton's best-known features, "Powerhouse Pepper", as well as a line of children's funny-animal comics featuring popular characters like Super Rabbit
and the duo Ziggy Pig and Silly Seal.
</item 31>

<item 32>
Pedrito el Drito
One of the most enduring characters in the history of Italian comics, Pedrito el Drito was created by Terenghi in 1952, making his first appearances as a naive
cowboy in the appendix to comic books "Forza John!" and "Rocky Rider". Promoted sheriff, in 1953 his stories started being regularly published on the comic
magazines "Il Monello" and "Intrepido". In the 1990s the comic series was published in "Corriere dei Piccoli" and "Lupo Alberto". In spite of its western
setting, the series was built as a humorous family saga based on the typical characters of an aggressive wife and a henpecked husband.
</item 32>

<item 33>
Mickey Mouse
In the spring of 1928, Disney asked Ub Iwerks to start drawing up new character ideas. Iwerks tried sketches of various animals, such as dogs and cats, but none
of these appealed to Disney. A female cow and male horse were also rejected. They would later turn up as Clarabelle Cow and Horace Horsecollar. A male frog was
also rejected. It would later show up in Iwerks' own Flip the Frog series. Walt Disney got the inspiration for Mickey Mouse from a tame mouse at his desk at
Laugh - O - Gram Studio in Kansas City, Missouri. In 1925, Hugh Harman drew some sketches of mice around a photograph of Walt Disney. These inspired Ub Iwerks
to create a new mouse character for Disney. ``Mortimer Mouse ''had been Disney's original name for the character before his wife, Lillian, convinced him to
change it, and ultimately Mickey Mouse came to be. The actor Mickey Rooney claimed that, during his Mickey McGuire days, he met cartoonist Walt Disney at the
Warner Brothers studio, and that Disney was inspired to name Mickey Mouse after him.
</item 33>

<item 34>
Mandel Karlsson
Mandel Karlsson, also known as 91:an Karlsson or simply 91:an, is a Swedish comic book character and the main protagonist in the comic strip series "" (Eng: "№
91"). He was created in 1932 by Rudolf Petersson. The series is now published in its own bi-weekly comic book, "", and also as a single strip in the popular
weekly women's magazine "Året Runt".
</item 34>

<item 35>
Superman
Superman debuted as the cover feature of the anthology Action Comics # 1 (cover - dated June 1938 and published on April 18, 1938). The series was an immediate
success, and reader feedback showed it was because of the Superman character. In June 1939, Detective Comics began a sister series, Superman, dedicated
exclusively to the character. Action Comics eventually became dedicated to Superman stories too, and both it and Superman have been published without
interruption since 1938 (ignoring changes to the titles and numbering). A large number of other series and miniseries have been published as well. Superman has
also appeared as a regular or semi-regular character in a number of superhero team series, such as Justice League of America and World's Finest Comics, and in
spin - off series such as Supergirl. Sales of Action Comics and Superman declined steadily from the 1950s, but rose again starting in 1987. Superman # 75 (Nov
1992) sold over 6 million copies, making it the best - selling issue of a comic book of all time, thanks to a media sensation over the possibly permanent death
of the character in that issue.
</item 35>

<item 36>
Mickey Mouse
Mickey Mouse First appearance Steamboat Willie November 18, 1928 Created by Walt Disney Ub Iwerks Voiced by Walt Disney (1928 -- 1966) Carl W. Stalling (1929)
Clarence Nash (1934) Jimmy MacDonald (1947 -- 1977) Wayne Allwine (1977 -- 2009) Les Perkins (1986 -- 1987) Bret Iwan (2009 -- present) Chris Diamantopoulos
(2013 -- present) (see voice actors) Developed by Floyd Gottfredson Les Clark Fred Moore Information Full name Michael Mouse Aliases Bob Cratchit King Mickey
Mickey (Wizards of Mickey) Species Mouse Gender Male Occupation Detective (MM Mickey Mouse Mystery Magazine) Family Mickey Mouse family Significant other (s)
Minnie Mouse Pet dog Pluto
</item 36>

<item 37>
This Is America, Charlie Brown
This Is America, Charlie Brown is an eight-part animated television miniseries, that depicts a series of events in American history featuring characters from
the Charles M. Schulz comic strip "Peanuts". It aired from 1988 to 1989 on CBS. The first four episodes aired as a weekly series in October and November 1988;
the final four episodes aired monthly from February to May 1989.
</item 37>

<item 38>
Trollkins
Trollkins is a 1981 animated series produced by Hanna-Barbera Productions that aired for one season on CBS. The show was inspired from "The Dukes of Hazzard"
and "The Smurfs". Essentially a cross between "The Smurfs" (which incidentally premiered the same day, September 12, 1981, in the same time slot at 8:30 ET) and
"The Dukes of Hazzard", it followed the (mis)adventures of Blitz, Pixlee, and Flooky.
</item 38>

<item 39>
Meet the Robinsons
Meet the Robinsons is a 2007 American computer-animated science fiction comedy film produced by Walt Disney Animation Studios and released by Walt Disney
Pictures on March 30, 2007. The 47th Disney animated feature film, it was released in standard and Disney Digital 3-D versions. The film is loosely based on
characters from the children's book "A Day with Wilbur Robinson", by William Joyce. The voice cast includes Jordan Fry, Wesley Singerman, Harland Williams, Tom
Kenny, Steve Anderson, Laurie Metcalf, Adam West, Tom Selleck, and Angela Bassett. It was the first film released after then-Pixar executive John Lasseter
became chief creative officer of Walt Disney Animation Studios.
</item 39>

<item 40>
Mickey Mouse Clubhouse
Wayne Allwine as Mickey Mouse and Martian Mickey (2006 -- 09) Bret Iwan as Mickey Mouse, Martian Mickey, and Count Mickula (2009 -- 16) Russi Taylor as Minnie
Mouse, Martian Minnie, and Quoodles Tony Anselmo as Donald Duck Tress MacNeille as Daisy Duck, Chip, Baby Red Bird, and Mommy Red Bird Bill Farmer as Goofy,
Pluto, Goofbot, and Goofles Rob Paulsen as Toodles
</item 40>

<item 41>
John Kassir
John Kassir (born October 24, 1957) is an American actor and voice actor. He is known as the voice of the Crypt Keeper in HBO's Tales from the Crypt franchise.
Kassir is also known for his role as Ralph in the Off - Broadway show Reefer Madness, as well as its film adaptation, as well as his voice over work as Buster
Bunny (taking over for Charlie Adler late in the final season of Tiny Toon Adventures), Ray ``Raymundo ''Rocket on Rocket Power, the mischievous raccoon Meeko
in Pocahontas and its direct - to - video sequel, Jibolba in the Tak and the Power of Juju video game series, Pete Puma in The Looney Tunes Show, and Deadpool
in X-Men Legends II: Rise of Apocalypse and the Marvel: Ultimate Alliance series. He has also done the voice of Rizzo for the Spyro game, Skylanders: Spyro's
Adventure, and voiced Ghost Roaster in Skylanders: Giants, as well as Short Cut in Skylanders: Trap Team and Pit Boss in Skylanders: Imaginators.
</item 41>

<item 42>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 42>

<item 43>
Kröd Mändoon and the Flaming Sword of Fire
Kröd Mändoon and the Flaming Sword of Fire is a British-American comedic sword and sorcery series created by Peter A. Knight, co-produced by Hat Trick
Productions and Media Rights Capital for Comedy Central and BBC Two, which premiered on April 9, 2009 in the USA and on June 11 in the UK.
</item 43>

<item 44>
The Proud Family
"The Proud Family" was created by Walt Disney Animation Studios animator Bruce W. Smith and was produced by Jambalaya Studios. Originally piloted for Disney's
One Saturday Morning, then Nickelodeon, it was eventually picked up by Disney Channel and started airing in September 2001. An original pilot was made and
produced by Nickelodeon in 1999 but was never shown to the public resulting in Nickelodeon passing the show on. Many of the later episodes of "The Proud Family"
were produced using Adobe Flash.
</item 44>

<item 45>
Dr. Devil and Mr. Hare
Dr. Devil and Mr. Hare is a Warner Bros. "Merrie Melodies" theatrical cartoon short released on March 28, 1964, starring Bugs Bunny and the Tasmanian Devil. It
was directed by Robert McKimson. It was produced by David H. DePatie. The cartoon was animated by Ted Bonnicksen, Warren Batchelder, and George Grandpré. The
cartoon was written by John Dunn.
</item 45>

<item 46>
Metal Mickey
The character of Metal Mickey first appeared on British television in the ITV children's magazine show "The Saturday Banana," produced by Southern Television in
1978. Humphrey Barclay saw Mickey on Jimmy Savile's 'Jim'll Fix It' television show. Seeing the children chatting in the marketplace with the friendly robot,
this led to the creation of the "Metal Mickey" television show. Within a month the pilot had been video-taped and shortly after this the series went live with
its first six episodes. 41 episodes were made in total, broadcast over three separate seasons between September 1980 and January 1983. The show attracted
viewing figures of around 12 million at its peak. Micky Dolenz, formerly of The Monkees pop group, was brought in to produce and direct the series along with
Nic Phillips and David Crossman.
</item 46>

<item 47>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 47>

<item 48>
Henfil
He was a contributor to the satirical newspaper “O Pasquim”, which began publication in response to press censorship in Brazil following the military crackdown
of December, 1968. In 1970 he published the comic book “Os Fradinhos” (The Friars), starring his most acclaimed characters. It was the first Brazilian comic
book to be published in other countries. Henfil also worked in theater, film, television and literature, but political activism was his hallmark, creating
fictional characters that made acerbic criticisms of the Brazilian political institutions of the time. A haemophiliac, Henfil contracted AIDS through a blood
transfusion and died as a result of the disease in Rio de Janeiro.
</item 48>

<item 49>
DinoSquad
DinoSquad is an American animated television series that was produced by DiC Entertainment Corporation and aired on the KEWLopolis block on CBS from November 3,
2007 - September 12, 2009. Reruns of the show used to air in syndication as part of the Cookie Jar Kids Network block. The show ran on Cookie Jar Toons. This
show, along with "Sushi Pack", was one of the last series produced by DiC before the company was acquired by and folded into Cookie Jar. The show was about five
teenagers, each with the power to turn into a respective dinosaur. They use this power to fight the villainous Victor Veloci, who is intent on returning the
world to the age of dinosaurs by turning humans and animals into new mutant dinosaurs and accelerating global warming.
</item 49>

<item 50>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired
from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his various friends
in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr. Lawrence, Jill
Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway voicing the
superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 50>
=== END ITEM id=bb75a0bb1c5e6cbd ===
