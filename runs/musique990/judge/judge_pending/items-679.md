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

=== ITEM id=9e4018dbb7fb75cb ===
Gold sentences and facts:
Sentence 0: Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other miscellaneous characters Lori Alan Pearl Other miscellaneous characters
  Fact 0.0: Tom Kenny voices SpongeBob SquarePants.
  Fact 0.1: Tom Kenny voices Gary the Snail, French Narrator, Hans, Patchy the Pirate, Harold SquarePants, Dirty Bubble, and Grandpa SquarePants.
  Fact 0.2: Tom Kenny is listed under other miscellaneous characters.
  Fact 0.3: Clancy Brown voices Mr. Krabs.
  Fact 0.4: Clancy Brown is listed under other miscellaneous characters.
  Fact 0.5: Rodger Bumpass voices Squidward Tentacles.
  Fact 0.6: Rodger Bumpass is listed under other miscellaneous characters.
  Fact 0.7: Bill Fagerbakke voices Patrick Star.
  Fact 0.8: Bill Fagerbakke is listed under other miscellaneous characters.
  Fact 0.9: Mr. Lawrence voices Plankton, Potty the Parrot, Realistic Fish Head, and Larry the Lobster.
  Fact 0.10: Mr. Lawrence is listed under other miscellaneous characters.
  Fact 0.11: Jill Talley voices Karen.
  Fact 0.12: Jill Talley is listed under other miscellaneous characters.
  Fact 0.13: Carolyn Lawrence voices Sandy Cheeks.
  Fact 0.14: Carolyn Lawrence is listed under other miscellaneous characters.
  Fact 0.15: Mary Jo Catlett voices Mrs. Puff.
  Fact 0.16: Mary Jo Catlett is listed under other miscellaneous characters.
  Fact 0.17: Lori Alan voices Pearl.
  Fact 0.18: Lori Alan is listed under other miscellaneous characters.
Sentence 1: There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and forms), like the glowing plankton that are possible to observe in some beaches.
  Fact 1.0: There are more than 100 freshwater fish species in Portugal.
  Fact 1.1: Portuguese freshwater fish species vary from the giant European catfish in the Tagus International Natural Park to small endemic species that live only in small lakes.
  Fact 1.2: The small endemic freshwater species live along the western portion of the country, for example.
  Fact 1.3: Some of these rare and specific freshwater species are highly endangered because of habitat loss, pollution and drought.
  Fact 1.4: Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine fish.
  Fact 1.5: The Portuguese marine waters are one of the richest in the world.
  Fact 1.6: Marine fish species are more common and include thousands of species.
  Fact 1.7: Marine fish species include the sardine (Sardina pilchardus), tuna and Atlantic mackerel.
  Fact 1.8: Bioluminescent species are well represented in Portugal, including species in different colour spectrums and forms.
  Fact 1.9: Glowing plankton can be observed on some Portuguese beaches.

Retrieved items:
<item 1>
Shrek
Mike Myers as Shrek Eddie Murphy as Donkey Cameron Diaz as Princess Fiona John Lithgow as Lord Farquaad Vincent Cassel as ``Monsieur ''Robin Hood Conrad Vernon
as Gingerbread Man Chris Miller as Geppetto / Magic Mirror Cody Cameron as Pinocchio / The Three Little Pigs Simon J. Smith as Three Blind Mice Christopher
Knights as Three Blind Mice and Thelonius Aron Warner as Big Bad Wolf Jim Cummings as Captain of the Guards Kathleen Freeman as Old Woman (Donkey's ex-owner)
Andrew Adamson as Duloc Mascot (a man dressed in a suit that looks like Lord Farquaad) Bobby Block as Baby Bear from the Three Bears Michael Galasso as Peter
Pan Elisa Gabrielli as additional voices
</item 1>

<item 2>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Antonio Banderas as Burger Beard the Pirate Clancy Brown as the voice of
Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill
Fagerbakke as the voice of Patrick Star / Mr. Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr.
Krabs' arch - rival and Karen's husband Jill Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy
Cheeks / The Rodent, a squirrel from Texas Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs,
a teenage whale who is Mr.
</item 2>

<item 3>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Antonio Banderas as Burger Beard, the pirate who stole the Krabby Patty formula Matt Berry as the voice of Bubbles, a time - traveling dolphin
Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as the voice of Perch Perkins and other fish characters Nolan North as the voice of
Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 3>

<item 4>
Mr. Lawrence
Douglas Lawrence Osowski, credited as Mr. Lawrence and sometimes Doug Lawrence, is an American voice actor, writer, director, comedian, and storyboard artist.
He is known for his work as a writer and actor for the animated series Rocko's Modern Life and SpongeBob SquarePants.
</item 4>

<item 5>
The SpongeBob Movie: Sponge Out of Water
Tom Kenny as the voice of SpongeBob SquarePants / The Invincibubble and Gary the Snail Clancy Brown as the voice of Mr. Krabs / Sir Pinch - a-Lot, SpongeBob and
Squidward's boss Rodger Bumpass as the voice of Squidward Tentacles / Sour Note, SpongeBob's coworker Bill Fagerbakke as the voice of Patrick Star / Mr.
Superawesomeness, SpongeBob's neighbor and best friend Mr. Lawrence as the voice of Plankton / Plank - Ton, Mr. Krabs' arch - rival and Karen's husband Jill
Talley as the voice of Karen, Plankton's sentient computer sidekick and wife Carolyn Lawrence as the voice of Sandy Cheeks / The Rodent, a squirrel from Texas
Mary Jo Catlett as the voice of Mrs. Puff, SpongeBob's boating school teacher Lori Alan as the voice of Pearl Krabs, a teenage whale who is Mr.
</item 5>

<item 6>
The SpongeBob Movie: Sponge Out of Water
Krabs' daughter Matt Berry as the voice of Bubbles, a time - traveling dolphin Riki Lindhome and Kate Micucci as the voices of Popsicles Dee Bradley Baker as
the voice of Perch Perkins and other fish characters Nolan North as the voice of Pigeon Cabbie Paul Tibbitt (US), Joe Sugg (UK) and Robert Irwin (Australia) as
the voice of Kyle the Seagull Peter Shukoff as Painty the Pirate
</item 6>

<item 7>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired on
Nickelodeon from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his
various friends in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr.
Lawrence, Jill Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway
voicing the superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 7>

<item 8>
List of SpongeBob SquarePants cast members
Actor Character (s) Tom Kenny SpongeBob SquarePants Gary the Snail French Narrator Hans Patchy the Pirate Harold SquarePants Dirty Bubble Grandpa SquarePants
Other miscellaneous characters Clancy Brown Mr. Krabs Other miscellaneous characters Rodger Bumpass Squidward Tentacles Other miscellaneous characters Bill
Fagerbakke Patrick Star Other miscellaneous characters Mr. Lawrence Plankton Potty the Parrot Realistic Fish Head Larry the Lobster Other miscellaneous
characters Jill Talley Karen Other miscellaneous characters Carolyn Lawrence Sandy Cheeks Other miscellaneous characters Mary Jo Catlett Mrs. Puff Other
miscellaneous characters Lori Alan Pearl Other miscellaneous characters
</item 8>

<item 9>
Christopher Knights
Christopher Knights is an English voice actor, film editor and camera operator best known for providing the voice of Private the Penguin in Madagascar. He
worked on several DreamWorks films Shrek, Shrek 2, Shrek the Third and Shrek 4 - D. He started his filming career at Amblimation studios and worked on We're
Back! A Dinosaur's Story and Balto. When he joined DreamWorks he not only started his editing career but also his acting career. He worked on the Shrek series
as an associate editor and voice of the Three Blind Mice and Thelonious, Lord Farquad's Henchman. He worked many times with another English cameraman and voice
actor, Simon J. Smith.
</item 9>

<item 10>
Bill Fagerbakke
William Mark Fagerbakke (/ ˈfeɪɡərbɑːki /; born October 4, 1957) is an American actor and voice actor. He is best known for his long - running roles as Patrick
Star in the animated series SpongeBob SquarePants and Michael ``Dauber ''Dybinski on the sitcom Coach. He also appeared in 12 episodes of the sitcom How I Met
Your Mother as Marshall Eriksen's father Marvin.
</item 10>

<item 11>
Lori Alan
Lori Alan is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated television series SpongeBob
SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear video game series. Alan is
active with animal rescue and politics, and she currently lives in Los Angeles.
</item 11>

<item 12>
SpongeBob SquarePants (season 1)
The first season of the American animated television sitcom SpongeBob SquarePants, created by former marine biologist and animator Stephen Hillenburg, aired
from May 1, 1999 to April 8, 2000, and consists of 20 episodes. The series chronicles the exploits and adventures of the title character and his various friends
in the fictional underwater city of Bikini Bottom. The show features the voices of Tom Kenny, Bill Fagerbakke, Rodger Bumpass, Clancy Brown, Mr. Lawrence, Jill
Talley, Carolyn Lawrence, Mary Jo Catlett, and Lori Alan. Among the first guest stars to appear on the show were Ernest Borgnine and Tim Conway voicing the
superhero characters of Mermaid Man and Barnacle Boy, respectively.
</item 12>

<item 13>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 13>

<item 14>
The SpongeBob Movie: Sponge Out of Water
The SpongeBob Movie: Sponge Out of Water is a 2015 American 3D live-action/animated absurdist comedy film based on the animated television series "SpongeBob
SquarePants". A stand-alone sequel to "The SpongeBob SquarePants Movie" (2004), it was directed by former series showrunner Paul Tibbitt in his directorial
debut, with live-action sequences directed by Mike Mitchell. It was the first film to be produced by Paramount Animation and the second film in the "SpongeBob
SquarePants" film series. The film stars Antonio Banderas and features the show's regular voice cast, who returned to reprise their respective roles from the
series and the previous film. The plot follows a pirate named Burger Beard, who steals the Krabby Patty secret formula using a magical book that makes any text
written upon it come true. SpongeBob and his friends must travel to the surface to confront Burger Beard and get the formula back.
</item 14>

<item 15>
Portugal
There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic
species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because
of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine
fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the
sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and
forms), like the glowing plankton that are possible to observe in some beaches.
</item 15>

<item 16>
The SpongeBob SquarePants Movie
The film's trailer was released on May 19, 2004, and was attached to Shrek 2. The SpongeBob SquarePants Movie opened in theaters on November 19, 2004; its
yellow - carpet world premiere was at Grauman's Chinese Theatre in Hollywood on November 14, 2004. Among celebrities who saw the premiere with their children
were Ray Romano, Larry King, Ice Cube, CSI: Crime Scene Investigation's Gary Dourdan and Friends' Lisa Kudrow. The carpet was a disturbing reminder of home for
Tom Kenny, SpongeBob's voice actor; he said, ``I have a 15 - month - old daughter, so I'm no stranger to yellow carpets. ''
</item 16>

<item 17>
Lori Alan
Lori Alan (born July 18, 1966) is an American actress, comedian, and voice actress. She has played a long - running role as Pearl Krabs on the animated
television series SpongeBob SquarePants. She also voiced Diane Simmons on Family Guy, the Invisible Woman on The Fantastic Four, and The Boss in the Metal Gear
video game series. Alan is active with animal rescue and politics, and she currently lives in Los Angeles.
</item 17>

<item 18>
SpongeBob SquarePants
Nickelodeon held a preview for the series in the United States on May 1, 1999, following the television airing of the 1999 Kids' Choice Awards. The series
officially premiered on July 17, 1999. It has received worldwide critical acclaim since its premiere and gained enormous popularity by its second season. A
feature film, The SpongeBob SquarePants Movie, was released in theaters on November 19, 2004, and a sequel was released on February 6, 2015. In 2017, the series
began airing its eleventh season and was renewed for a twelfth season.
</item 18>

<item 19>
Roger Carel
Roger Carel (born Roger Bancharel; 14 August 1927) is a French actor and voice talent, known for his recurring film roles as Asterix, the French voice of "Star
Wars'" C-3PO, and the French voice of Winnie-the-Pooh, Piglet, and Rabbit in Winnie the Pooh. He is also dubbing David Suchet as Hercule Poirot in Agatha
Christie's Poirot. He also voiced Wally Gator, Mickey Mouse, Yogi Bear, Kermit the Frog, Heathcliff, Foghorn Leghorn, ALF and many other famous characters in
French. He was born in Paris, France.
</item 19>

<item 20>
List of SpongeBob SquarePants episodes
Since its debut on May 1, 1999, SpongeBob SquarePants has broadcast 234 episodes, and its eleventh season premiered on June 24, 2017. The SpongeBob SquarePants
Movie, a feature - length film, was released in theaters on November 19, 2004 and grossed over US $140 million worldwide. Atlantis SquarePantis, a television
film guest starring David Bowie, debuted as part of the fifth season. In 2009, Nickelodeon celebrated the show's tenth anniversary with Square Roots: The Story
of SpongeBob SquarePants and SpongeBob's Truth or Square. The SpongeBob Movie: Sponge Out of Water, a stand - alone sequel, was released in theaters on February
6, 2015 and grossed over US $324 million worldwide.
</item 20>
=== END ITEM id=9e4018dbb7fb75cb ===

=== ITEM id=a4e67793d210246f ===
Gold sentences and facts:
Sentence 0: Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States, Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
  Fact 0.0: Ashkenazi Jews represent the bulk of modern Jewry.
  Fact 0.1: Ashkenazi Jews represent at least 70% of Jews worldwide.
  Fact 0.2: Ashkenazi Jews represented up to 90% of Jews worldwide prior to World War II and the Holocaust.
  Fact 0.3: Ashkenazim represent the overwhelming majority of Jews in the New World continents as a result of their emigration from Europe.
  Fact 0.4: Ashkenazim represent the overwhelming majority of Jews in the United States, Canada, Argentina, Australia, and Brazil.
  Fact 0.5: In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim.
  Fact 0.6: Only in Israel is the Jewish population representative of all groups.
  Fact 0.7: Israel's Jewish population is a melting pot independent of each group's proportion within the overall world Jewish population.
Sentence 1: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500 years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen. Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.
  Fact 1.0: A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated that two major groups were identified by principal component, phylogenetic, and identity by descent (IBD) analysis: Middle Eastern Jews and European/Syrian Jews.
  Fact 1.1: The study stated that the IBD segment sharing and the proximity of European Jews to each other and to southern European populations suggested similar origins for European Jewry.
  Fact 1.2: The study stated that the IBD analysis refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to the formation of Ashkenazi Jewry.
  Fact 1.3: The study stated that Middle Eastern Jews and European/Syrian Jews shared common ancestors in the Middle East about 2500 years ago.
  Fact 1.4: The study examines genetic markers spread across the entire genome.
  Fact 1.5: The study shows that the Jewish groups (Ashkenazi and non-Ashkenazi) share large swaths of DNA, indicating close relationships.
  Fact 1.6: Each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its own genetic signature.
  Fact 1.7: Each of the Jewish groups in the study is more closely related to the other Jewish groups than to its fellow non-Jewish countrymen.
  Fact 1.8: The study found that SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than non-Jews.
  Fact 1.9: Results of the analysis tally with biblical accounts of the fate of the Jews.
  Fact 1.10: With respect to non-Jewish European groups, the population most closely related to Ashkenazi Jews is modern-day Italians.
  Fact 1.11: The study speculated that the genetic similarity between Ashkenazi Jews and Italians may be due to inter-marriage and conversions in the time of the Roman Empire.
  Fact 1.12: Any two Ashkenazi Jewish participants in the study shared about as much DNA as fourth or fifth cousins.

Retrieved items:
<item 1>
Ashkenazi Jews
It is estimated that in the 11th century Ashkenazi Jews composed only three percent of the world's Jewish population, while at their peak in 1931 they accounted
for 92 percent of the world's Jews. Immediately prior to the Holocaust, the number of Jews in the world stood at approximately 16.7 million. Statistical figures
vary for the contemporary demography of Ashkenazi Jews, oscillating between 10 million and 11.2 million. Sergio DellaPergola in a rough calculation of Sephardic
and Mizrahi Jews, implies that Ashkenazi make up less than 74% of Jews worldwide. Other estimates place Ashkenazi Jews as making up about 75% of Jews worldwide.
</item 1>

<item 2>
Ashkenazi Jews
Atzmon's team found that the SNP markers in genetic segments of 3 million DNA letters or longer were 10 times more likely to be identical among Jews than
non-Jews. Results of the analysis also tally with biblical accounts of the fate of the Jews. The study also found that with respect to non-Jewish European
groups, the population most closely related to Ashkenazi Jews are modern-day Italians. The study speculated that the genetic-similarity between Ashkenazi Jews
and Italians may be due to inter-marriage and conversions in the time of the Roman Empire. It was also found that any two Ashkenazi Jewish participants in the
study shared about as much DNA as fourth or fifth cousins.
</item 2>

<item 3>
Jews
Genetic studies on Jews show that most Jews worldwide bear a common genetic heritage which originates in the Middle East, and that they bear their strongest
resemblance to the peoples of the Fertile Crescent. The genetic composition of different Jewish groups shows that Jews share a common genetic pool dating back
4,000 years, as a marker of their common ancestral origin. Despite their long-term separation and beside their shared genetic origin, Jews also maintained a
common culture, tradition, and language.
</item 3>

<item 4>
Ashkenazi Jews
The genome-wide genetic study carried out in 2010 by Behar et al. examined the genetic relationships among all major Jewish groups, including Ashkenazim, as
well as the genetic relationship between these Jewish groups and non-Jewish ethnic populations. The study found that contemporary Jews (excluding Indian and
Ethiopian Jews) have a close genetic relationship with people from the Levant. The authors explained that "the most parsimonious explanation for these
observations is a common genetic origin, which is consistent with an historical formulation of the Jewish people as descending from ancient Hebrew and Israelite
residents of the Levant".
</item 4>

<item 5>
Jews
Ashkenazi Jews represent the bulk of modern Jewry, with at least 70% of Jews worldwide (and up to 90% prior to World War II and the Holocaust). As a result of
their emigration from Europe, Ashkenazim also represent the overwhelming majority of Jews in the New World continents, in countries such as the United States,
Canada, Argentina, Australia, and Brazil. In France, the immigration of Jews from Algeria (Sephardim) has led them to outnumber the Ashkenazim. Only in Israel
is the Jewish population representative of all groups, a melting pot independent of each group's proportion within the overall world Jewish population.
</item 5>

<item 6>
Ashkenazi Jews
A 2010 study by Bray et al., using SNP microarray techniques and linkage analysis found that when assuming Druze and Palestinian Arab populations to represent
the reference to world Jewry ancestor genome, between 35 to 55 percent of the modern Ashkenazi genome can possibly be of European origin, and that European
"admixture is considerably higher than previous estimates by studies that used the Y chromosome" with this reference point. Assuming this reference point the
linkage disequilibrium in the Ashkenazi Jewish population was interpreted as "matches signs of interbreeding or 'admixture' between Middle Eastern and European
populations". On the Bray et al. tree, Ashkenazi Jews were found to be a genetically more divergent population than Russians, Orcadians, French, Basques,
Italians, Sardinians and Tuscans. The study also observed that Ashkenazim are more diverse than their Middle Eastern relatives, which was counterintuitive
because Ashkenazim are supposed to be a subset, not a superset, of their assumed geographical source population. Bray et al.
</item 6>

<item 7>
Ashkenazi Jews
A 2001 study by Nebel et al. showed that both Ashkenazi and Sephardic Jewish populations share the same overall paternal Near Eastern ancestries. In comparison
with data available from other relevant populations in the region, Jews were found to be more closely related to groups in the north of the Fertile Crescent.
The authors also report on Eu 19 (R1a) chromosomes, which are very frequent in Central and Eastern Europeans (54%–60%) at elevated frequency (12.7%) in
Ashkenazi Jews. They hypothesized that the differences among Ashkenazim Jews could reflect low-level gene flow from surrounding European populations and/or
genetic drift during isolation. A later 2005 study by Nebel et al., found a similar level of 11.5% of male Ashkenazim belonging to R1a1a (M17+), the dominant
Y-chromosome haplogroup in Central and Eastern Europeans.
</item 7>

<item 8>
Jews
Y DNA studies tend to imply a small number of founders in an old population whose members parted and followed different migration paths. In most Jewish
populations, these male line ancestors appear to have been mainly Middle Eastern. For example, Ashkenazi Jews share more common paternal lineages with other
Jewish and Middle Eastern groups than with non-Jewish populations in areas where Jews lived in Eastern Europe, Germany and the French Rhine Valley. This is
consistent with Jewish traditions in placing most Jewish paternal origins in the region of the Middle East. Conversely, the maternal lineages of Jewish
populations, studied by looking at mitochondrial DNA, are generally more heterogeneous. Scholars such as Harry Ostrer and Raphael Falk believe this indicates
that many Jewish males found new mates from European and other communities in the places where they migrated in the diaspora after fleeing ancient Israel. In
contrast, Behar has found evidence that about 40% of Ashkenazi Jews originate maternally from just four female founders, who were of Middle Eastern origin. The
populations of Sephardi and Mizrahi Jewish communities "showed no evidence for a narrow founder effect." Subsequent studies carried out by Feder et al.
</item 8>

<item 9>
Ashkenazi Jews
A 2010 study on Jewish ancestry by Atzmon-Ostrer et al. stated "Two major groups were identified by principal component, phylogenetic, and identity by descent
(IBD) analysis: Middle Eastern Jews and European/Syrian Jews. The IBD segment sharing and the proximity of European Jews to each other and to southern European
populations suggested similar origins for European Jewry and refuted large-scale genetic contributions of Central and Eastern European and Slavic populations to
the formation of Ashkenazi Jewry", as both groups – the Middle Eastern Jews and European/Syrian Jews – shared common ancestors in the Middle East about 2500
years ago. The study examines genetic markers spread across the entire genome and shows that the Jewish groups (Ashkenazi and non Ashkenazi) share large swaths
of DNA, indicating close relationships and that each of the Jewish groups in the study (Iranian, Iraqi, Syrian, Italian, Turkish, Greek and Ashkenazi) has its
own genetic signature but is more closely related to the other Jewish groups than to their fellow non-Jewish countrymen.
</item 9>

<item 10>
Jews
Subsequent studies carried out by Feder et al. confirmed the large portion of non-local maternal origin among Ashkenazi Jews. Reflecting on their findings
related to the maternal origin of Ashkenazi Jews, the authors conclude "Clearly, the differences between Jews and non-Jews are far larger than those observed
among the Jewish communities. Hence, differences between the Jewish communities can be overlooked when non-Jews are included in the comparisons."
</item 10>
=== END ITEM id=a4e67793d210246f ===

=== ITEM id=ee73ffd41b4158c7 ===
Gold sentences and facts:
Sentence 0: The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the 1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
  Fact 0.0: The first major warship produced by the U.S. Navy after World War II was the frigate class.
  Fact 0.1: The first major warship produced by the U.S. Navy in the Cold War was the frigate class.
  Fact 0.2: The frigate ships were originally designated destroyer leaders.
  Fact 0.3: Some of the frigate ships, excluding the ones that became guided missile destroyers, were reclassified in 1975 as guided missile cruisers.
  Fact 0.4: The frigate ships that were not reclassified as cruisers became guided missile destroyers.
  Fact 0.5: The frigate ships grew out of the last all-gun destroyers of the 1950s.
  Fact 0.6: In the middle 1970s, the ships of this class entered service, optimized for anti-submarine warfare.
  Fact 0.7: A special class of guided missile destroyers was produced for the Shah of Iran.
  Fact 0.8: Due to the Iranian Revolution, the guided missile destroyers produced for the Shah of Iran could not be delivered.
  Fact 0.9: The guided missile destroyers produced for the Shah of Iran were added to the U.S. Navy.
Sentence 1: The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from, and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
  Fact 1.0: The United States Navy's 'Sea, Air, and Land' Teams are commonly abbreviated as the Navy SEALs.
  Fact 1.1: The Navy SEALs are the U.S. Navy's primary special operations force.
  Fact 1.2: The Navy SEALs are a component of the Naval Special Warfare Command.
  Fact 1.3: Among the SEALs' main functions is conducting small-unit maritime military operations.
  Fact 1.4: These maritime military operations originate from, and return to, a river, ocean, swamp, delta, or coastline.
  Fact 1.5: The SEALs are trained to operate in all environments (Sea, Air, and Land).
  Fact 1.6: The SEALs are named for the environments (Sea, Air, and Land) in which they operate.
Sentence 2: USS "Sanderling" (AM-37) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships from passing.
  Fact 2.0: USS Sanderling (AM-37) was acquired by the United States Navy.
  Fact 2.1: USS Sanderling was used for the dangerous task of removing mines from minefields laid in the water.
  Fact 2.2: The minefields were laid to prevent ships from passing.

Retrieved items:
<item 1>
John F. Thorson
The United States Army ship which served in the Pacific Ocean at the end of World War II was named in his honor.
</item 1>

<item 2>
USS Goff (DD-247)
USS "Goff" (DD-247) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Secretary of the Navy Nathan Goff, Jr.
</item 2>

<item 3>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 3>

<item 4>
List of destroyer classes of the United States Navy
The first major warship produced by the U.S. Navy after World War II (and in the Cold War) were "frigates"—the ships were originally designated destroyer
leaders but reclassified in 1975 as guided missile cruisers (except the became guided missile destroyers). These grew out of the last all-gun destroyers of the
1950s. In the middle 1970s the s entered service, optimized for anti-submarine warfare. A special class of guided missile destroyers was produced for the Shah
of Iran, but due to the Iranian Revolution these ships could not be delivered and were added to the U.S. Navy.
</item 4>

<item 5>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 5>

<item 6>
USS Brownson (DD-868)
USS "Brownson" (DD-868), a "Gearing"-class destroyer, was the second ship of the United States Navy to be named for Rear Admiral Willard H. Brownson, USN
(1845–1935).
</item 6>

<item 7>
USS Clara Dolsen (1862)
USS "Clara Dolsen" (1862) was a large steamer captured by the Union Navy during the American Civil War. She served the Union Navy in river operations and as an
"receiving ship" auxiliary.
</item 7>

<item 8>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 8>

<item 9>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 9>

<item 10>
Finnish coastal defence ship Ilmarinen
Ilmarinen was a Finnish Navy "Panssarilaiva" ("Armored ship"; a coastal defence ship by British classification). The unit was constructed at the Crichton-Vulcan
shipyard in Turku, Finland, and named after the mythological hero Ilmarinen from the Finnish national epic, the Kalevala. "Ilmarinen" was the flagship of the
Navy from 1 May 1933 until her demise on 13 September 1941.
</item 10>

<item 11>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 11>

<item 12>
Seal Online
After two years, a website was created for Seal Online. It had a post announcing the arrival of Seal Online in English to the United States. The English Seal
Online was finally released on 19 November 2007 at 8pm EST by YNK Interactive.
</item 12>

<item 13>
Tears of the Sun
Willis produced "Tears of the Sun" through Cheyenne Enterprises, his production company, and took the title from an early sub–title for "Live Free or Die Hard",
the fourth film in the "Die Hard" series. He filmed the sequel on the condition that he could use its sub-title for his SEALs war film. The cast of "Tears of
the Sun" includes actual African refugees living in the United States.
</item 13>

<item 14>
Seal River (Manitoba)
The Seal River is a river in the Northern Region of Manitoba, Canada. It travels from Shethanei Lake to the Hudson Bay. The river was nominated for the Canadian
Heritage Rivers System in 1987 and was officially listed in 1992.
</item 14>

<item 15>
United States Navy SEALs
The Navy needed to determine its role within the special operations arena. In March 1961, Admiral Arleigh Burke, the Chief of Naval Operations, recommended the
establishment of guerrilla and counter-guerrilla units. These units would be able to operate from sea, air or land. This was the beginning of the Navy SEALs.
All SEALs came from the Navy's Underwater Demolition Teams, who had already gained extensive experience in commando warfare in Korea; however, the Underwater
Demolition Teams were still necessary to the Navy's amphibious force.
</item 15>

<item 16>
USS Mahan (DDG-42)
USS "Mahan" (DLG-11/DDG-42), was a guided missile destroyer in the United States Navy. She was named for Rear Admiral Alfred Thayer Mahan USN (1840–1914). The
ship was Laid down as DLG-11 by the San Francisco Naval Shipyard on 31 July 1957 and launched on 7 October 1959. "Mahan" was sponsored by Mrs. H. P. Smith, wife
of Vice Adm. Harold Page Smith, and commissioned on 25 December 1960. "Mahan" was reclassified as a guided missile destroyer on 30 June 1975 and designated
DDG-42. USS "Mahan" was decommissioned on 15 June 1993 and stricken from the Naval Vessel Register on the same day.
</item 16>

<item 17>
Elephant seal
Elephant seals spend up to 80% of their lives in the ocean. They can hold their breath for more than 100 minutes -- longer than any other noncetacean mammal.
Elephant seals dive to 1,550 m beneath the ocean's surface (the deepest recorded dive of an elephant seal is 2,388 m (7,835 ft) by a southern elephant seal).
The average depth of their dives is about 300 to 600 m (980 to 1,970 ft), typically for around 20 minutes for females and 60 minutes for males, as they search
for their favorite foods, which are skates, rays, squid, octopuses, eels, small sharks and large fish. Their stomachs also often contain gastroliths. They spend
only brief amounts of time at the surface to rest in between dives (2 - 3 minutes). Females tend to dive a bit deeper due to their prey source.
</item 17>

<item 18>
USS Don (1862)
USS "Don" (1862) was a captured British steam-operated cargo ship acquired by the Union Navy from the prize court during the American Civil War.
</item 18>

<item 19>
United States Navy SEALs
The United States Navy's ``Sea, Air, and Land ''Teams, commonly abbreviated as the Navy SEALs, are the U.S. Navy's primary special operations force and a
component of the Naval Special Warfare Command. Among the SEALs' main functions are conducting small - unit maritime military operations that originate from,
and return to, a river, ocean, swamp, delta, or coastline. The SEALs are trained to operate in all environments (Sea, Air, and Land) for which they are named.
</item 19>

<item 20>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 20>

<item 21>
USS Dextrous (AM-341)
USS "Dextrous" (AM-341) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 21>

<item 22>
List of destroyer classes of the Royal Navy
This is a list of destroyer classes of the Royal Navy of the United Kingdom, organised chronologically by entry into service.
</item 22>

<item 23>
United States Department of Homeland Security
United States Department of Homeland Security Seal of the U.S. Department of Homeland Security Flag of the U.S. Department of Homeland Security Nebraska Avenue
Complex, DHS headquarters Agency overview Formed November 25, 2002; 15 years ago (2002 - 11 - 25) Jurisdiction United States Headquarters Nebraska Avenue
Complex, Washington, D.C., U.S. 38 ° 56 ′ 17 ''N 77 ° 4 ′ 56'' W ﻿ / ﻿ 38.93806 ° N 77.08222 ° W ﻿ / 38.93806; - 77.08222 Employees 229,000 (2017) Annual budget
$40.6 billion (2017) Agency executives Kirstjen Nielsen, Secretary Elaine Duke, Deputy Secretary Child agencies United States Citizenship and Immigration
Services U.S. Customs and Border Protection Federal Emergency Management Agency U.S.
</item 23>

<item 24>
HMS Seal (1897)
HMS "Seal" was a B-class torpedo boat destroyer of the British Royal Navy. She was completed by Laird, Son & Company, Birkenhead, in 1897.
</item 24>

<item 25>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 25>

<item 26>
USS Kane (DD-235)
USS "Kane" (DD-235/APD-18) was a "Clemson"-class destroyer in the United States Navy during World War II. She was the first ship named for Elisha Kent Kane.
</item 26>

<item 27>
Nigerian Navy
Nigerian Navy Active 1956 -- present Country Nigeria Type Navy Part of Ministry of Defence Nigerian Armed Forces Motto (s) ``Onward Together ''Fleet 2
amphibious tank landing ships 3 frigates 2 offshore patrol vessels 2 minesweepers 9 fast patrol boats 4 patrol cutters 4 corvettes 16 inshore patrol crafts
Engagements Nigerian Civil War First Liberian Civil War Sierra Leone Civil War Conflict in the Niger Delta Boko Haram insurgency Northern Mali War Invasion of
the Gambia Website http://www.navy.mil.ng/ Commanders Commander - in - Chief President Muhammadu Buhari Chief of Naval Staff Vice Admiral Ibok - Ete Ekwe Ibas
Insignia Naval Ensign Naval Ensign (1960 - 1998) Aircraft flown Attack Lynx Reconnaissance Aerostar Trainer AgustaWestland AW109
</item 27>

<item 28>
USS Daly (DD-519)
USS "Daly" (DD-519), a "Fletcher"-class destroyer, was a ship of the United States Navy named for Marine Sergeant Major Daniel Daly, (1873–1937), one of the
very few people to be twice awarded the Medal of Honor.
</item 28>

<item 29>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 29>

<item 30>
Warsaw
The mermaid (syrenka) is Warsaw's symbol and can be found on statues throughout the city and on the city's coat of arms. This imagery has been in use since at
least the mid-14th century. The oldest existing armed seal of Warsaw is from the year 1390, consisting of a round seal bordered with the Latin inscription
Sigilium Civitatis Varsoviensis (Seal of the city of Warsaw). City records as far back as 1609 document the use of a crude form of a sea monster with a female
upper body and holding a sword in its claws. In 1653 the poet Zygmunt Laukowski asks the question:
</item 30>

<item 31>
California Golden Seals
The California Golden Seals were a professional ice hockey club that competed in the National Hockey League (NHL) from 1967 to 1976. Initially named the
California Seals, the team was renamed the Oakland Seals partway through the 1967–68 season (on December 8, 1967) and then to the California Golden Seals in
1970, after two games as the Bay Area Seals. The Seals were one of six teams added to the league as part of the 1967 NHL expansion. Based in Oakland,
California, they played their home games at the Oakland–Alameda County Coliseum Arena. The Seals were never successful at the gate, qualifying for the
postseason in only two of their nine seasons and failing to obtain a winning record in each, and eventually moved to Cleveland to become the Cleveland Barons in
1976. They are the only franchise from the 1967 expansion to not reach the Stanley Cup Finals.
</item 31>

<item 32>
Svea-class coastal defence ship
The "Svea" class was a class of coastal defence ships of the Swedish Navy. The class comprised "Svea", "Göta" and "Thule".
</item 32>

<item 33>
Walrus-class submarine
The "Walrus"-class submarine is the only submarine class currently in operation in the Royal Netherlands Navy. The boats have been in service since 1990 and are
all named after sea mammals.
</item 33>

<item 34>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 34>

<item 35>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 35>

<item 36>
Aircraft carrier
Modern navies that operate such aircraft carriers treat them as the capital ship of the fleet, a role previously held by the battleship. This change took place
during World War II in response to air power becoming a significant factor in warfare, driven by the superior range, flexibility and effectiveness of
carrier-launched aircraft. Following the war, carrier operations continued to increase in size and importance. Supercarriers, displacing 75,000 tonnes or
greater, have become the pinnacle of carrier development. Some are powered by nuclear reactors and form the core of a fleet designed to operate far from home.
Amphibious assault ships, such as USS Tarawa and HMS Ocean, serve the purpose of carrying and landing Marines, and operate a large contingent of helicopters for
that purpose. Also known as "commando carriers" or "helicopter carriers", many have the capability to operate VSTOL aircraft.
</item 36>

<item 37>
USS Severn (1867)
The first USS "Severn" was a wooden screw sloop of war in commission in the United States Navy from 1869 to 1871. She was named for Severn River in Maryland.
</item 37>

<item 38>
Kearsarge-class battleship
The "Kearsarge"-class battleships were two pre-dreadnought battleships built for the United States Navy at the beginning of the 20th century. They were designed
to be used for coastal defense. Both of the ships, and , were authorized in 1895 and commissioned in 1900. Neither ship participated in a major battle, although
they participated in the Great White Fleet, the oldest ships on the cruise. "Kentucky" was decommissioned in 1920 and sold for scrap in 1923. "Kearsarge" was
also decommissioned in 1920, although it was then converted into a crane ship, and served in that capacity until scrapping in 1955.
</item 38>

<item 39>
Aircraft carrier
The British Royal Navy is constructing two new larger STOVL aircraft carriers, the Queen Elizabeth class, to replace the three Invincible-class carriers. The
ships will be named HMS Queen Elizabeth and HMS Prince of Wales. They will be able to operate up to 40 aircraft in peace time with a tailored group of up to 50,
and will have a displacement of 70,600 tonnes. The ships are due to become operational from 2020. Their primary aircraft complement will be made up of F-35B
Lightning IIs, and their ship's company will number around 680 with the total complement rising to about 1,600 when the air group is embarked. Defensive weapons
will include the Phalanx Close-In Weapons System for anti-aircraft and anti-missile defence; also 30 mm Automated Small Calibre Guns and miniguns for use
against fast attack craft. The two ships will be the largest warships ever built for the Royal Navy.
</item 39>

<item 40>
USS Pegasus (PHM-1)
USS "Pegasus" (PHM-1) was the lead ship of her class of hydrofoils operated by the United States Navy. "Pegasus" class vessels were designed for high speed and
mobility, and carried a powerful armament for their size.
</item 40>

<item 41>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 41>

<item 42>
USS Sanderling (AM-37)
USS "Sanderling" (AM-37) was an acquired by the United States Navy for the dangerous task of removing mines from minefields laid in the water to prevent ships
from passing.
</item 42>

<item 43>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 43>

<item 44>
VX-6
Air Development Squadron Six (VX-6 or AIRDEVRON SIX, commonly referred to by its nickname, "puckered penguins") was a United States Navy Air Development
Squadron based at McMurdo Station, Antarctica. Established at Naval Air Station Patuxent River, Maryland on 17 January 1955, the squadron's mission was to
conduct operations in support of Operation Deep Freeze, the operational component of the United States Antarctic Program.
</item 44>

<item 45>
United States Department of the Navy
The United States Department of the Navy (DoN) was established by an Act of Congress on April 30, 1798 (initiated by the recommendation of James McHenry), to
provide a government organizational structure to the United States Navy, the United States Marine Corps (from 1834 onward) and, when directed by the President
(or Congress during time of war), the United States Coast Guard, as a service within the Navy, though each remain independent service branches. The Department
of the Navy was an Executive Department and the Secretary of the Navy was a member of the President's cabinet until 1949, when amendments to the National
Security Act of 1947 changed the name of the National Military Establishment to the Department of Defense and made it an Executive Department. The Department of
the Navy then became, along with the Department of the Army and Department of the Air Force, a Military Department within the Department of Defense: subject to
the authority, direction and control of the Secretary of Defense.
</item 45>

<item 46>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 46>

<item 47>
Russian submarine Tver (K-456)
The K-456 "Tver" is a Russian Oscar class SSGN of the Russian Navy. It was commissioned in 1991 as part of the Russian Northern Fleet and was transferred to the
Russian Pacific Fleet in September 1993. The submarine is currently based at the Rybachiy Nuclear Submarine Base, in Vilyuchinsk, near Petropavlovsk-Kamchatsky.
</item 47>

<item 48>
USS Kilty (DD-137)
USS "Kilty" (DD–137) was a "Wickes"-class destroyer in the United States Navy. She was the first ship named for Admiral Augustus Kilty.
</item 48>

<item 49>
HMS Bristol (D23)
HMS "Bristol" (D23) is a Type 82 destroyer, the only vessel of her class to be built for the Royal Navy. Originally intended as the first of a class of large
destroyers to escort the CVA-01 aircraft carriers projected to come into service in the early 1970s, "Bristol" turned out to be a unique ship: the rest of the
class were cancelled with the CVA-01 carriers in the 1966 Strategic Defence Review. Following a long career which included the Falklands War, she was converted
into a training ship in 1987 and continues to serve in that role. HMS "Bristol" is named after the English city of Bristol.
</item 49>

<item 50>
USS Venus (AK-135)
USS "Venus" (AK-135) was a in the service of the United States Navy in World War II. Originally liberty ship SS "William Williams", named after William
Williams, a signer of the Declaration of Independence, it was taken over by the Navy after being damaged in a torpedo attack and renamed after the planet Venus.
It was the only ship of the Navy to bear this name.
</item 50>
=== END ITEM id=ee73ffd41b4158c7 ===

=== ITEM id=f3ea237a6b322d0d ===
Gold sentences and facts:
Sentence 0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana Mikael which not return for her third season.
  Fact 0.0: The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei.
  Fact 0.1: The Biggest Loser Brunei is the Bruneian version of the NBC reality television series The Biggest Loser.
  Fact 0.2: The season was called Lose It All because it is the biggest show of this Brunei series.
  Fact 0.3: The season was called Lose It All to prove to people that they should keep losing weight whether on the ranch or outside the ranch.
  Fact 0.4: The season premiered on March 13, 2012.
  Fact 0.5: The season introduced the new trainer Cristine Phoebe.
  Fact 0.6: Cristine Phoebe replaced Juliana Mikael, who did not return for her third season.
Sentence 1: The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984 after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the country's Ministry of Culture, Youth and Sports.
  Fact 1.0: The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei.
  Fact 1.1: The Embassy of the Philippines was opened in 1984, after Brunei gained independence from the United Kingdom.
  Fact 1.2: The Embassy of the Philippines is located in the Diplomatic Enclave of Bandar Seri Begawan.
  Fact 1.3: The Embassy of the Philippines is located behind the offices of the country's Ministry of Culture, Youth and Sports.
Sentence 2: Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines. It opens up to the Celebes Sea on the Pacific Ocean. General Santos City, one of the Philippines most important cities and ports, is located at the head of the bay, making the bay one of the busiest and often the sight of shipping accidents. The province of Sarangani, created in 1992, is named after the bay.
  Fact 2.0: Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines.
  Fact 2.1: Sarangani Bay opens up to the Celebes Sea on the Pacific Ocean.
  Fact 2.2: General Santos City, one of the Philippines' most important cities and ports, is located at the head of Sarangani Bay.
  Fact 2.3: Sarangani Bay is one of the busiest bays and is often the sight of shipping accidents, due to General Santos City.
  Fact 2.4: The province of Sarangani was created in 1992.
  Fact 2.5: The province of Sarangani is named after Sarangani Bay.
Sentence 3: General Santos, located on the shores of Sarangani Bay, is the most populous city in the region, but is governed independently from the province. The province of Sarangani used to be part of South Cotabato until it was made an independent province in 1992.
  Fact 3.0: General Santos is located on the shores of Sarangani Bay.
  Fact 3.1: General Santos is the most populous city in the region.
  Fact 3.2: General Santos is governed independently from the province of Sarangani.
  Fact 3.3: The province of Sarangani used to be part of South Cotabato.
  Fact 3.4: The province of Sarangani was made an independent province in 1992.

Retrieved items:
<item 1>
The Biggest Loser Brunei: Lose It All
The Biggest Loser Brunei (season 3): Lose It All is the third season of The Biggest Loser Brunei, which is the Bruneian version of the NBC reality television
series The Biggest Loser. This season called Lose It All because this is the biggest show of this Brunei's series and to prove to people for keep losing weight
weather on the ranch or outside the ranch. This season premiered March 13, 2012. This season introduce the new trainer, Cristine Phoebe for replacing Juliana
Mikael which not return for her third season.
</item 1>

<item 2>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 2>

<item 3>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 3>

<item 4>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 4>

<item 5>
The Biggest Loser (season 16)
The Biggest Loser: Glory Days is the sixteenth season of The Biggest Loser which premiered on September 11, 2014 on NBC. Bob Harper and Dolvett Quince returned
as trainers, while Jillian Michaels decided to leave the show. There are two new trainers this season: Jessie Pavelka and Jennifer Widerstrom. This season, the
contestants are all former athletes including former National Football League players and Olympic Gold medalists. The contestants competed to win a $250,000
prize which was awarded to Toma Dobrosavljevic, the contestant with the highest percentage of weight loss.
</item 5>

<item 6>
The Biggest Loser (season 5)
The Biggest Loser: Couples is the fifth season of the NBC reality television series "The Biggest Loser". The fifth season premiered on January 1, 2008 with ten
overweight couples competing for a cash prize of $250,000. This season featured Alison Sweeney as the host, with trainers Bob Harper and Jillian Michaels; all
three returning from season four.
</item 6>

<item 7>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 7>

<item 8>
Sarangani Bay
Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines. It opens up to the Celebes Sea on the Pacific Ocean. General Santos City, one
of the Philippines most important cities and ports, is located at the head of the bay, making the bay one of the busiest and often the sight of shipping
accidents. The province of Sarangani, created in 1992, is named after the bay.
</item 8>

<item 9>
The Biggest Loser (season 2)
The Biggest Loser (season 2) is the second season of the NBC competitive reality television series entitled "The Biggest Loser". The second season premiered on
September 13, 2005, and like season one features overweight contestants who compete by trying to lose the most weight. The show is hosted by comedian Caroline
Rhea, with Bob Harper and Jillian Michaels joining as the
</item 9>

<item 10>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 10>
=== END ITEM id=f3ea237a6b322d0d ===

=== ITEM id=bd9215b5324db716 ===
Gold sentences and facts:
Sentence 0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 0.0: The Nintendo Entertainment System, also abbreviated as NES, is an 8-bit home video game console.
  Fact 0.1: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 0.2: The Nintendo Entertainment System was initially released in Japan as the Family Computer.
  Fact 0.3: The Family Computer is also known by the portmanteau abbreviation Famicom and abbreviated as FC.
  Fact 0.4: The Family Computer was released on July 15, 1983.
  Fact 0.5: The Nintendo Entertainment System was later released in North America during 1985.
  Fact 0.6: The Nintendo Entertainment System was released in Europe during 1986.
  Fact 0.7: The Nintendo Entertainment System was released in Australia in 1987.
  Fact 0.8: In South Korea the Nintendo Entertainment System was known as the Hyundai Comboy.
  Fact 0.9: The Hyundai Comboy was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 0.10: The Nintendo Entertainment System was succeeded by the Super Nintendo Entertainment System.
Sentence 1: During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However, competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most notable holdouts.
  Fact 1.0: During the NES era, Nintendo maintained exclusive control over titles released for the NES.
  Fact 1.1: Nintendo had to approve every NES game.
  Fact 1.2: Each third-party developer could release only up to five NES games per year.
  Fact 1.3: Some third parties got around the five-games-per-year limit by using different names.
  Fact 1.4: Konami used the 'Ultra Games' brand to get around the five-games-per-year limit.
  Fact 1.5: Games for the NES could not be released on another console within two years.
  Fact 1.6: Nintendo was the exclusive manufacturer and supplier of NES cartridges.
  Fact 1.7: Competition from Sega's console brought an end to this practice.
  Fact 1.8: In 1991, Acclaim began releasing games for both the NES and Sega's console.
  Fact 1.9: Most of Nintendo's other licensees followed Acclaim over the next several years.
  Fact 1.10: Capcom was one of the most notable holdouts.
  Fact 1.11: Capcom licensed some games to Sega instead of producing them directly.
  Fact 1.12: Square was one of the most notable holdouts.
Sentence 2: Knight Rider is a racing video game for the Nintendo Entertainment System that is very loosely based on the television show of the same name.
  Fact 2.0: Knight Rider is a racing video game for the Nintendo Entertainment System.
  Fact 2.1: Knight Rider is very loosely based on the television show of the same name.

Retrieved items:
<item 1>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 1>

<item 2>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 2>

<item 3>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 3>

<item 4>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 4>

<item 5>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 5>

<item 6>
Knight Rider (video game)
Knight Rider is a racing video game for the Nintendo Entertainment System that is very loosely based on the television show of the same name.
</item 6>

<item 7>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 7>

<item 8>
Dragon Knight 4
Dragon Knight 4 (ドラゴンナイト４) is an erotic role-playing video game developed by ELF Corporation and released only in Japan for several platforms between 1994 and
1997. In 1994, the game first became available for PC MS-DOS, NEC PC-9801 and X68000, with a censored version ported to the Super Nintendo Entertainment System
in 1996 and later to the PC-FX, PlayStation and Sega Saturn in 1997. It was also adapted into illustrated novels and an anime miniseries.
</item 8>

<item 9>
Philips CD-i
Nintendo and Philips had established an agreement to co-develop a CD-ROM enhancement for the Super Nintendo Entertainment System due to licensing disagreements
with Nintendo's previous partner Sony (an agreement that produced a prototype console called the SNES-CD). While Philips and Nintendo never released such a
CD-ROM add-on, Philips was still contractually allowed to continue using Nintendo characters.
</item 9>

<item 10>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 10>
=== END ITEM id=bd9215b5324db716 ===
