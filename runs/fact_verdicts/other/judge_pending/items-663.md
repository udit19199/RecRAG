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

=== ITEM id=56bee59ceb05572b ===
Gold sentences and facts:
Sentence 0: Tritonia (flame freesia) is a genus of flowering plants in the iris family first described as a genus in 1802.
  Fact 0.0: Tritonia, also called flame freesia, is a genus of flowering plants.
  Fact 0.1: Tritonia belongs to the iris family.
  Fact 0.2: Tritonia was first described as a genus in 1802.
Sentence 1: Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
  Fact 1.0: Phyteuma is a genus of flowering plants.
  Fact 1.1: Phyteuma is in the family Campanulaceae.
  Fact 1.2: Phyteuma is native to Europe.
  Fact 1.3: Phyteuma is native to Morocco.

Retrieved items:
<item 1>
Traubiinae
Traubiinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 1>

<item 2>
Xanthosoma
Xanthosoma is a genus of flowering plants in the arum family, Araceae.

 The genus is native to tropical America but widely cultivated and naturalized in other tropical regions.

 Several are grown for their starchy corms, an important food staple of tropical regions, known variously as "malanga", "otoy", "otoe", cocoyam (or new
cocoyam), "tannia", "tannier", "yautía", "macabo", "ocumo", "macal", "taioba", "dasheen", "quequisque", "ʻ ape" and (in Papua New Guinea) as Singapore taro
("taro kongkong").

 Many other species (including especially "X. roseum") are used as ornamental plants, and in popular horticultural literature are known as ‘ape or elephant ear
(from the purported resemblance of the leaf to an elephant's ear), although the latter name is sometimes also applied to members with similar appearance and
uses in the closely related genera "Caladium", "Colocasia" (i.e., taro), and "Alocasia".
</item 2>

<item 3>
Alismataceae
The water-plantains (Alismataceae) are a family of flowering plants, comprising 11 genera and between 85 and 95 species.

 The family has a cosmopolitan distribution, with the greatest number of species in temperate regions of the Northern Hemisphere.

 Most of the species are herbaceous aquatic plants growing in marshes and ponds.
</item 3>

<item 4>
Phyteuma
Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
</item 4>

<item 5>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 5>

<item 6>
Rapanea
Rapanea is a genus of plant in family Primulaceae.

 It has often been placed in synonymy with "Myrsine", and many species have been moved to "Myrsine".
</item 6>

<item 7>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 7>

<item 8>
Thonningia
Thonningia is a monotypic genus of flowering plants in the family Balanophoraceae containing the single species Thonningia sanguinea.

 It is distributed throughout much of southern and western Africa, particularly the tropical regions.

 Common names for the plant include ground pineapple.

 A familiar plant to humans, it has an extremely long list of common names in many African languages.

 Many names are inspired by the resemblance of the plant's inflorescence to a pineapple or palm tree.

 Some of the names can be translated as pineapple of the bush (from Anyi), duiker's kolanut (from Igala), and crown of the ground (from Yoruba).
</item 8>

<item 9>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 9>

<item 10>
Vascular plant
Vascular plants (from Latin "vasculum": duct), also known as tracheophytes (from the equivalent Greek term "trachea") and also higher plants, form a large group
of plants (c. 308,312 accepted known species ) that are defined as those land plants that have lignified tissues (the xylem) for conducting water and minerals
throughout the plant.

 They also have a specialized non-lignified tissue (the phloem) to conduct products of photosynthesis.

 Vascular plants include the clubmosses, horsetails, ferns, gymnosperms (including conifers) and angiosperms (flowering plants).

 Scientific names for the group include Tracheophyta and Tracheobionta.
</item 10>

<item 11>
Dictyosperma
Dictyosperma is a monotypic genus of flowering plant in the palm family found in the Mascarene Islands in the Indian Ocean (Mauritius, Réunion and Rodrigues).

 The sole species, Dictyosperma album, is widely cultivated in the tropics but has been farmed to near extinction in its native habitat.

 It is commonly called princess palm or hurricane palm, the latter owing to its ability to withstand strong winds by easily shedding leaves.

 It is closely related to, and resembles, palms in the "Archontophoenix" genus.

 The genus is named from two Greek words meaning "net" and "seed" and the epithet is Latin for "white", the common color of the crownshaft at the top of the
trunk.
</item 11>

<item 12>
Conophytum
Conophytum is a genus of South African and Namibian succulent plants that belong to the Aizoaceae family.

 The name is derived from the Latin “conus” (cone) and Greek “phytum” (plant).

 The plants are also known as knopies (buttons), waterblasies (water blisters), sphaeroids, conos, cone plants, dumplings, or button plants.
</item 12>

<item 13>
Tritonia (plant)
Tritonia (flame freesia) is a genus of flowering plants in the iris family first described as a genus in 1802.

 They are naturally distributed across southern Africa, with a high concentration of species in Cape Province of western South Africa.

 The genus is closely related to the genus "Ixia".
</item 13>

<item 14>
Hippeastrinae
Hippeastrinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 14>

<item 15>
Lophodermium
Lophodermium is a genus of fungi within the family Rhytismataceae.

 The genus contains 145 species and has a global distribution.

 Species of this genus are usually observed producing zone lines, conidiomata and ascomata on dead fallen leaves, but at least some are known to colonize living
leaves.

 In many cases they then live inside the colonized leaf as a symptomless endobiont, where they are regarded as detritivores utilising dead plant matter.

 In a few cases they may kill all or part of the leaf prematurely, and there is a substantial literature dealing with those species as plant pathogens.

 The genus infects many different plant families but with a notable concentration in the family Pinaceae; many "Lophodermium" species are restricted to a single
host genus (or even species), but some, particularly those infecting grasses, may infect several genera.

 Some are economically important plant pathogens, such as those that cause needlecast disease in European Black Pine, Scots Pine and Red Pine in forestry and
christmas tree plantations.
</item 15>

<item 16>
Tricyrtis
Tricyrtis is a genus of Asian flowering plants in the lily family, with approximately 20 known species.

 The species are commonly known in English as toad lilies.

 The genus has a native range from the Himalayas to eastern Asia, including China, Japan, Philippines and Taiwan, and a few species are cultivated for their
ornamental qualities in other parts of the world.
</item 16>

<item 17>
Clinantheae
Clinantheae is a tribe (in the family Amaryllidaceae, subfamily Amaryllidoideae), where it forms part of the Andean clade, one of two American clades.

 The tribe was described in 2000 by Alan Meerow "et al." as a result of a molecular phylogenetic study of the American Amaryllidoideae.

 This demonstrated that the Stenomesseae tribe, including the type genus "Stenomesson" was polyphyletic.

 Part of the tribe segregated with the Eucharideae and were submerged into it, while the other part formed a unique subclade.

 Since the type species of "Stenomesson" was not part of the second sublclade it was necessary to form a new name for the remaining species together with the
other genera that remained.

 This was "Clinanthus", the oldest name for these species, and consequently the tribe Clinantheae.
</item 17>

<item 18>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 18>

<item 19>
Zygotritonia
Zygotritonia is a genus of herbaceous, perennial and bulbous plants in the Iris family (Iridaceae).

 It contains four species distributed in Tropical Africa.

 The genus name is derived from the word zygomorphic (meaning bilabiate), and the apparent resemblance to some species in the genus "Tritonia".
</item 19>

<item 20>
Tritoniopsis
Tritoniopsis is a genus of flowering plants in the family Iridaceae, first described as a genus in 1926.

 The entire genus is endemic to Cape Province in South Africa.

 The genus name refers to the African genus "Tritonia" and is combined with the Greek word "opsis", meaning "look-alike".
</item 20>
=== END ITEM id=56bee59ceb05572b ===

=== ITEM id=285674f956890d2f ===
Gold sentences and facts:
Sentence 0:  During his early career, Cage starred in a variety of films such as "Valley Girl" (1983), "Racing with the Moon" (1984), "Birdy" (1984), "Peggy Sue Got Married" (1986), "Raising Arizona" (1987), "Moonstruck" (1987), "Vampire's Kiss" (1989), "Wild at Heart" (1990), "Fire Birds" (1990), "Honeymoon in Vegas" (1992), and "Red Rock West" (1993).
  Fact 0.0: During his early career, Nicolas Cage starred in a variety of films.
  Fact 0.1: Nicolas Cage starred in Valley Girl (1983).
  Fact 0.2: Nicolas Cage starred in Racing with the Moon (1984).
  Fact 0.3: Nicolas Cage starred in Birdy (1984).
  Fact 0.4: Nicolas Cage starred in Peggy Sue Got Married (1986).
  Fact 0.5: Nicolas Cage starred in Raising Arizona (1987).
  Fact 0.6: Nicolas Cage starred in Moonstruck (1987).
  Fact 0.7: Nicolas Cage starred in Vampire's Kiss (1989).
  Fact 0.8: Nicolas Cage starred in Wild at Heart (1990).
  Fact 0.9: Nicolas Cage starred in Fire Birds (1990).
  Fact 0.10: Nicolas Cage starred in Honeymoon in Vegas (1992).
  Fact 0.11: Nicolas Cage starred in Red Rock West (1993).
Sentence 1:  It is about a widowed 37-year-old Italian-American woman (Cher) who falls in love with her fiancé's (Danny Aiello) estranged, hot-tempered younger brother (Nicolas Cage).
  Fact 1.0: The film is about a widowed 37-year-old Italian-American woman.
  Fact 1.1: Cher plays the widowed 37-year-old Italian-American woman.
  Fact 1.2: The widowed woman falls in love with her fiancé's estranged, hot-tempered younger brother.
  Fact 1.3: The widowed woman's fiancé is played by Danny Aiello.
  Fact 1.4: The fiancé's younger brother is estranged.
  Fact 1.5: The fiancé's younger brother is hot-tempered.
  Fact 1.6: The fiancé's younger brother is played by Nicolas Cage.

Retrieved items:
<item 1>
These Old Broads
These Old Broads is a 2001 television film written by Carrie Fisher and starring her mother Debbie Reynolds, as well as Shirley MacLaine, Joan Collins, and
Elizabeth Taylor in her final film role.

 In a 2001 BBC "Omnibus" documentary about Elizabeth Taylor, Shirley MacLaine says that Julie Andrews and Lauren Bacall were originally planned to be in the
movie.

 The role of Miriam Hodges was originally offered to June Allyson.
</item 1>

<item 2>
American Pie Presents: The Naked Mile
American Pie Presents: The Naked Mile (also known as American Pie: The Naked Mile) is a 2006 American sex comedy film released by Universal Pictures.

 It is the second installment in the "American Pie Presents" series and the fifth installment in the "American Pie" franchise.

 The film begins a story arc that concludes with "" (2007).

 John White stars as Erik Stifler, a high school senior who is given a "guilt free pass" by his girlfriend, Tracy Sterling (Jessy Schram), and so visits the
Beta House fraternity led by his cousin, Dwight Stifler (Steve Talley), to run a mile naked.

 Christopher McDonald co-stars as Erik's father, Harry, and Eugene Levy once again plays Jim's Dad, who turns out to be a family friend of both Erik's and
Tracy's.

 Also, it is in this film that his name is revealed to be "Noah Levenstein".
</item 2>

<item 3>
License to Wed
License to Wed is a 2007 American romantic comedy film starring Robin Williams, Mandy Moore and John Krasinski, and directed by Ken Kwapis.

 The film was released in theaters on July 3, 2007.
</item 3>

<item 4>
Old Boyfriends
Old Boyfriends is a 1979 American drama film directed by Joan Tewkesbury and written by Paul Schrader and Leonard Schrader.

 The film stars Talia Shire, Richard Jordan, Keith Carradine, John Belushi, John Houseman and Buck Henry.

 The film was released on April 13, 1979, by Embassy Pictures.
</item 4>

<item 5>
James Garner filmography
(1969) with Walter Brennan, "Murphy's Romance" (1985) with Sally Field, "Sunset" (1988) with Bruce Willis, "Maverick" (1994) with Mel Gibson and Jodie Foster,
"Divine Secrets of the Ya-Ya Sisterhood" (2002), and "The Notebook" (2004) with Ryan Gosling and Rachel McAdams.

 His television series credits include portraying Bret Maverick in "Maverick" (1957–1962) and "Bret Maverick" (1981–1982), Jim Rockford in "The Rockford Files"
(1974–1980), and Jim Egan in "8 Simple Rules" (2003–2005).
</item 5>

<item 6>
The collection spans films and TV from 1947–2010: Bruce Willis’s dramas, action comedies and thrillers include *In Country* (Golden Globe-nominated), *Last Man
Standing* (a *Yojimbo* remake), *The Whole Nine Yards* and *Cop Out*. Other highlights: *The Bears and I*; teen comedies *Can’t Buy Me Love* and *The Night
Before*; *The Country Girl* (Oscar-winning screenplay
</item 6>

<item 7>
Deadfall (1993 film)
Deadfall is a 1993 crime drama film directed by Christopher Coppola.

 Coppola co-wrote the script with Nick Vallelonga.

 The film stars Michael Biehn, Nicolas Cage, Charlie Sheen, James Coburn, and Peter Fonda.

 It is also the prime influence on the song 'Deadfall', written by the American hardcore punk band Snot.

 A prequel/sequel, "Arsenal", starring Nicolas Cage as his character Eddie King, was released in 2017.
</item 7>

<item 8>
Julia (1977 film)
Julia is a 1977 American drama film directed by Fred Zinnemann, from a screenplay by Alvin Sargent.

 It is based on a chapter from Lillian Hellman's book "Pentimento" about the author's relationship with a lifelong friend, "Julia," who fought against the Nazis
in the years prior to World War II.

 Hellman said the story was true, but critics have challenged its accuracy.

 The film in DeLuxe Color was produced by Richard Roth, with Julien Derode as executive producer and Tom Pevsner as associate producer.
</item 8>

<item 9>
Sexual Life
Sexual Life is a 2005 comedy-drama, independent film written and directed by Ken Kwapis, who would go on to chronicle modern romantic life in the better-known
"He's Just Not That Into You" in 2009.

 Produced by Ken Aguado and distributed by Showtime Independent Films.

 Cast members include Azura Skye, Carla Gallo, Anne Heche, Elizabeth Banks, Tom Everett Scott, and Steven Weber.
</item 9>

<item 10>
Return to the Blue Lagoon
Return to the Blue Lagoon is a 1991 American romance and adventure film starring Milla Jovovich and Brian Krause, produced and directed by William A. Graham.

 The film is a sequel to "The Blue Lagoon" (1980).

 The screenplay by Leslie Stevens was based on the novel "The Garden of God" by Henry De Vere Stacpoole.

 The original music score was composed by Basil Poledouris.

 The film's closing theme song "A World of Our Own" is performed by Surface featuring Bernard Jackson.

 The music was written by Barry Mann, and the lyrics were written by Cynthia Weil.
</item 10>

<item 11>
Richard Farnsworth
Richard W. Farnsworth (September 1, 1920 – October 6, 2000) was an American actor and stuntman.

 He is best known for his performances in "The Grey Fox" (1982), for which he received a Golden Globe Award nomination, "Anne of Green Gables" (1985), "Misery"
(1990), and "The Straight Story" (1999), for which he received a nomination for the Academy Award for Best Actor.

 His sudden death followed a long struggle with prostate cancer.
</item 11>

<item 12>
Moonstruck
Moonstruck is a 1987 American romantic comedy film directed by Norman Jewison and written by John Patrick Shanley.

 It is about a widowed 37-year-old Italian-American woman (Cher) who falls in love with her fiancé's (Danny Aiello) estranged, hot-tempered younger brother
(Nicolas Cage).

 Vincent Gardenia and Olympia Dukakis play supporting roles.
</item 12>

<item 13>
Last Man Standing (1996 film)
Last Man Standing is a 1996 American action thriller film written and directed by Walter Hill and starring Bruce Willis, Christopher Walken and Bruce Dern.

 It is a credited remake of Akira Kurosawa's "Yojimbo".
</item 13>

<item 14>
In Country
In Country is a 1989 American drama film produced and directed by Norman Jewison, starring Bruce Willis and Emily Lloyd.

 The screenplay by Frank Pierson and Cynthia Cidre was based on the novel by Bobbie Ann Mason.

 The original music score was composed by James Horner.

 Willis earned a best supporting actor Golden Globe nomination for his role.
</item 14>

<item 15>
A Star Is Born (1976 film)
A Star Is Born is a 1976 American musical drama film telling the story of a young woman, played by Barbra Streisand, who enters show business, and meets and
falls in love with an established male star, played by Kris Kristofferson, only to find her career ascending while his goes into decline.

 It is a remake of two earlier versions – the 1937 version was a drama starring Janet Gaynor and Fredric March, and the 1954 version was a musical starring Judy
Garland and James Mason.

 It will be remade for a third time in 2018 starring Stefani Germanotta and Bradley Cooper.
</item 15>

<item 16>
The Whole Nine Yards (film)
The Whole Nine Yards is a 2000 American-Canadian crime comedy film directed by Jonathan Lynn and starring Bruce Willis, Matthew Perry, Amanda Peet, Michael
Clarke Duncan and Natasha Henstridge.

 The title derives from a popular expression of uncertain origin.

 A sequel, "The Whole Ten Yards", was released in 2004.
</item 16>

<item 17>
The Night Before (1988 film)
The Night Before is a 1988 film starring Keanu Reeves and Lori Loughlin.

 Reeves plays Winston Connelly, the so-called high school nerd and vice president of the astronomy club.

 Loughlin plays Tara Mitchell, the pretty and popular head cheerleader who also happens to be the local police chief's daughter.

 The Tagline was: "You lost your father's car, sold your prom date and a guy called 'Tito' wants you dead.

 It's a date that's the time of your life."

 It was filmed and set entirely in Los Angeles, California.
</item 17>

<item 18>
He Knew Women
He Knew Women is a 1930 American comedy film, directed by Hugh Herbert, from a screenplay by him and William B. Jutte, which was adapted from S. N. Behrman's
1927 play "The Second Man".

 It starred Lowell Sherman and Alice Joyce, in her second to last film role.

 The film just broke even.
</item 18>

<item 19>
The entries cover films across action, comedy, romance, horror, and drama. Bruce Willis stars in titles including *Last Man Standing* (a credited *Yojimbo*
remake), *Unbreakable*, *Signs*, and *Die Hard with a Vengeance*. Shyamalan’s *Signs* explores faith and alien encounters; *Unbreakable* launches a superhero
trilogy. Other highlights include *The Whole Nine Yards*, *Striking Distance*, *Mercury Rising
</item 19>

<item 20>
Sleepless in Seattle
Sleepless in Seattle is a 1993 American romantic comedy-drama film directed and co-written by Nora Ephron, based on a story by Jeff Arch.

 It stars Tom Hanks and Meg Ryan, alongside a supporting cast featuring Bill Pullman, Ross Malinger, Rob Reiner, Rosie O'Donnell, Gaby Hoffmann, Victor Garber,
and Rita Wilson.

 The film was a critical and commercial success, grossing over $220 million worldwide.
</item 20>
=== END ITEM id=285674f956890d2f ===

=== ITEM id=2b478d9a7d65aa90 ===
Gold sentences and facts:
Sentence 0: No . Title Featured guest Original release date `` It 's a Whole New Ball Game Now '' Barack Obama January 12 , 2018 ( 2018 - 01 - 12 ) Cold open : Letterman interviewing Obama on Late Show with David Letterman . On - location segment : Walking with Congressman John Lewis across the Edmund Pettus Bridge , site of the civil rights movement 's Bloody Sunday in 1965 . `` You Be the Newsman , I 'll Be Liz Taylor '' George Clooney February 9 , 2018 ( 2018 - 02 - 09 ) Cold open : Letterman and Clooney outside of LAX watching planes land and eating fast food . On - location segment : At the home of Nick Clooney meeting Iraqi refugee Hazim Avdal whom the Clooney family is sponsoring . `` You Know , She Has a Nobel Peace Prize '' Malala Yousafzai March 9 , 2018 ( 2018 - 03 - 09 ) Cold open : Letterman accompanies Yousafzai as she leads a tour group at Lady Margaret Hall , Oxford . On - location segment : Yousafzai continues to lead the tour group as Letterman tags along , the pair browse in the University of Oxford shop , and Letterman eats lunch with Yousafzai 's father . `` I Had a Paper Route Too '' Jay - Z April 6 , 2018 ( 2018 - 04 - 06 ) Cold open : None On - location segment : Letterman visits Shangri La Studio , speaks with music producer Rick Rubin and listens to Madison Ryann Ward recording . 5 `` TBA '' Tina Fey May 4 , 2018 6 `` TBA '' Howard Stern May 31 , 2018
  Fact 0.0: The table lists episode 1, titled 'It's a Whole New Ball Game Now', with featured guest Barack Obama, original release date January 12, 2018.
  Fact 0.1: The cold open for episode 1 has Letterman interviewing Obama on Late Show with David Letterman.
  Fact 0.2: The on-location segment for episode 1 has Letterman walking with Congressman John Lewis across the Edmund Pettus Bridge, site of the civil rights movement's Bloody Sunday in 1965.
  Fact 0.3: The table lists episode 2, titled 'You Be the Newsman, I'll Be Liz Taylor', with featured guest George Clooney, original release date February 9, 2018.
  Fact 0.4: The cold open for episode 2 has Letterman and Clooney outside of LAX watching planes land and eating fast food.
  Fact 0.5: The on-location segment for episode 2 is at the home of Nick Clooney meeting Iraqi refugee Hazim Avdal, whom the Clooney family is sponsoring.
  Fact 0.6: The table lists episode 3, titled 'You Know, She Has a Nobel Peace Prize', with featured guest Malala Yousafzai, original release date March 9, 2018.
  Fact 0.7: The cold open for episode 3 has Letterman accompanying Yousafzai as she leads a tour group at Lady Margaret Hall, Oxford.
  Fact 0.8: The on-location segment for episode 3 has Yousafzai continuing to lead the tour group while Letterman tags along.
  Fact 0.9: In the episode 3 on-location segment, the pair browse in the University of Oxford shop.
  Fact 0.10: In the episode 3 on-location segment, Letterman eats lunch with Yousafzai's father.
  Fact 0.11: The table lists episode 4, titled 'I Had a Paper Route Too', with featured guest Jay-Z, original release date April 6, 2018.
  Fact 0.12: The cold open for episode 4 is none.
  Fact 0.13: The on-location segment for episode 4 has Letterman visiting Shangri La Studio.
  Fact 0.14: In the episode 4 on-location segment, Letterman speaks with music producer Rick Rubin.
  Fact 0.15: In the episode 4 on-location segment, Letterman listens to Madison Ryann Ward recording.
  Fact 0.16: The table lists episode 5, titled 'TBA', with featured guest Tina Fey, original release date May 4, 2018.
  Fact 0.17: The table lists episode 6, titled 'TBA', with featured guest Howard Stern, original release date May 31, 2018.

Retrieved items:
<item 1>
Graph query row:
show: My Next Guest Needs No Introduction with David Letterman
show_date: January 12, 2018
episode: Premiere of My Next Guest Needs No Introduction with David Letterman
episode_date: January 12, 2018
guest: None
</item 1>

<item 2>
My Next Guest Needs No Introduction with David Letterman
2017 ) Gypsy ( 2017 ) Wet Hot American Summer : Ten Years Later ( 2017 ) The Defenders ( 2017 ) Alias Grace ( 2017 ) Godless ( 2017 ) VeggieTales in the City (
2017 ) A StoryBots Christmas ( 2017 ) Damnation ( 2017 -- 18 ) Devilman Crybaby ( 2018 ) Collateral ( 2018 ) Everything Sucks ! ( 2018 ) Seven Seconds ( 2018 )
Upcoming A Little Help with Carol Burnett ( 2018 ) The Rain ( 2018 ) Safe ( 2018 ) The Break with Michelle Wolf ( 2018 ) Samantha ! ( 2018 ) The Innocents (
2018 ) 3 Below ( 2018 ) Baki ( 2018 ) Chilling Adventures of Sabrina ( 2018 ) Comedians in Cars Getting Coffee ( season 10 , 2018 ) Disenchantment ( 2018 )
Distrito Salvaje ( 2018 ) Dr.
</item 2>

<item 3>
My Next Guest Needs No Introduction with David Letterman
My Next Guest Needs No Introduction with David Letterman - wikipedia My Next Guest Needs No Introduction with David Letterman Jump to : navigation , search My
Next Guest Needs No Introduction with David Letterman Genre Talk show Directed by Michael Bonfiglio Presented by David Letterman Composer ( s ) Paul Shaffer
Country of origin United States Original language ( s ) English No. of seasons No. of episodes 4 ( list of episodes ) Production Executive producer ( s ) Justin
Wilkes Dave Sirulnick Jon Kamen Tom Keany Producer ( s ) Mary Barclay Cinematography Declan Quinn Editor ( s ) Jesse Gordon Edward A. Bishop Paul Little Running
time 50 -- 56 minutes Production company ( s ) RadicalMedia Worldwide Pants Inc . Release Original network Netflix Original release January 12 , 2018 ( 2018 -
01 - 12 ) -- present External links Official website My Next Guest Needs No Introduction with David Letterman is an American web television talk show hosted by
David Letterman . The series consists of interviews with one guest per episode both inside and outside a studio setting .
</item 3>

<item 4>
My Next Guest Needs No Introduction with David Letterman
The series consists of interviews with one guest per episode both inside and outside a studio setting . The first season will consist of six episodes and will
include interviews with Barack Obama , George Clooney , Malala Yousafzai , Jay - Z , Tina Fey , and Howard Stern . Obama was the first guest on the show , with
the first episode released on Netflix on January 12 , 2018 . Contents ( hide ) 1 Production 1.1 Development 1.2 Music 2 Episodes 3 Reception 4 References 5
External links Production ( edit ) Development ( edit ) On August 8 , 2017 , it was announced that Netflix had ordered a six - episode interview series starring
David Letterman . Each hour - long episode will feature Letterman conducting a longform conversation with a single guest and in - the - field segments , in
which he will explore topics on his own . On January 5 , 2018 , Netflix released further information about the series .
</item 4>

<item 5>
My Next Guest Needs No Introduction with David Letterman
Finding none , he remembered he and Letterman 's shared love for the sort of music produced at the Muscle Shoals Sound Studio in Sheffield , Alabama describing
it as `` the honesty you hear , the southern soul feeling . '' The score initially included drums but the show 's producers and director thought that the music
should `` feel like it 's Dave 's old friend Paul playing . '' so it was ultimately stripped down to solely include piano , organ , and bass guitar . Episodes (
edit ) No . Title Featured guest Original release date `` It 's a Whole New Ball Game Now '' Barack Obama January 12 , 2018 ( 2018 - 01 - 12 ) Cold open :
Letterman interviewing Obama on Late Show with David Letterman . On - location segment : Walking with Congressman John Lewis across the Edmund Pettus Bridge ,
site of the civil rights movement 's Bloody Sunday in 1965 .
</item 5>

<item 6>
My Next Guest Needs No Introduction with David Letterman
2016 Degrassi : Next Class Fuller House Lego Friends : The Power of Friendship Flaked Lost & Found Music Studios The Ranch Kong : King of the Apes Marseille
Voltron : Legendary Defender Word Party World of Winx Stranger Things Home : Adventures with Tip & Oh Last Chance U Beat Bugs Ask the StoryBots Kulipari : An
Army of Frogs Easy Luke Cage Skylanders Academy The Crown 3 % Luna Petunia The OA Travelers Trollhunters Since 2017 One Day at a Time A Series of Unfortunate
Events Frontier Santa Clarita Diet Abstract : The Art of Design Ultimate Beastmaster Legend Quest Buddy Thunderstruck Iron Fist Julie 's Greenroom Ingobernable
13 Reasons Why Mystery Science Theater 3000 : The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E El Chapo Free
Rein GLOW Castlevania Friends from College Ozark The Worst Witch Atypical True and the Rainbow Kingdom Greenhouse Academy The Confession Tapes American Vandal
Neo Yokio Jack Whitehall : Travels with My Father Big Mouth The Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo :
</item 6>

<item 7>
My Next Guest Needs No Introduction with David Letterman
2017 ) Glitch ( season 2 , 2017 ) Ended Lilyhammer ( 2012 -- 14 ) Hemlock Grove ( 2013 -- 15 ) Turbo FAST ( 2013 -- 16 ) VeggieTales in the House ( 2014 -- 16 )
Marco Polo ( 2014 -- 16 ) All Hail King Julien ( 2014 -- 17 ) The Adventures of Puss in Boots ( 2015 -- 18 ) Richie Rich ( 2015 ) Bloodline ( 2015 -- 17 )
Between ( 2015 -- 16 ) Wet Hot American Summer : First Day of Camp ( 2015 ) Popples ( 2015 -- 16 ) The Mr. Peabody & Sherman Show ( 2015 -- 17 ) Care Bears and
Cousins ( 2015 -- 16 ) W / Bob & David ( 2015 ) Atelier ( 2015 ) Dawn of the Croods ( 2015 -- 17 ) Chelsea Does ( 2016 ) Love ( 2016 -- 18 ) Lego Bionicle : The
Journey to One ( 2016 ) Netflix Presents :
</item 7>

<item 8>
My Next Guest Needs No Introduction with David Letterman
2014 ) Star Wars : The Clone Wars ( season 6 , 2014 ) Trailer Park Boys ( seasons 8 -- 11 , 2014 -- 17 ) DreamWorks Dragons ( seasons 3 -- 8 , 2015 -- 18 )
Longmire ( seasons 4 -- 6 , 2015 -- 17 ) Justin Time ( season 3 , 2016 ) Black Mirror ( seasons 3 -- 4 , 2016 -- 17 ) Lovesick ( seasons 2 -- 3 , 2016 -- 18 )
The Last Kingdom ( season 2 , 2017 ) Glitch ( season 2 ,
</item 8>

<item 9>
My Next Guest Needs No Introduction with David Letterman
`` You Be the Newsman , I 'll Be Liz Taylor '' George Clooney February 9 , 2018 ( 2018 - 02 - 09 ) Cold open : Letterman and Clooney outside of LAX watching
planes land and eating fast food . On - location segment : At the home of Nick Clooney meeting Iraqi refugee Hazim Avdal whom the Clooney family is sponsoring .
`` You Know , She Has a Nobel Peace Prize '' Malala Yousafzai March 9 , 2018 ( 2018 - 03 - 09 ) Cold open : Letterman accompanies Yousafzai as she leads a tour
group at Lady Margaret Hall , Oxford . On - location segment : Yousafzai continues to lead the tour group as Letterman tags along , the pair browse in the
University of Oxford shop , and Letterman eats lunch with Yousafzai 's father .
</item 9>

<item 10>
My Next Guest Needs No Introduction with David Letterman
On January 5 , 2018 , Netflix released further information about the series . It was announced that Letterman 's guests in the first season would include Barack
Obama , George Clooney , Malala Yousafzai , Jay - Z , Tina Fey , and Howard Stern . It was also announced that the series would premiere on January 12 , 2018
with Letterman 's interview with Obama . This interview was Obama 's first since leaving office . Music ( edit ) The show 's theme song and bridging music were
written and recorded by Letterman 's long - time bandleader , Paul Shaffer . Soon after it was announced publicly that Netflix had given the series an order ,
Shaffer received a phone call from Letterman asking him to work on the show . Soon after , Shaffer began to receive cuts of episodes from the first season and
he started to put music in afterwards where the director thought it was needed . In developing the sound of the show 's music , Shaffer initially looked to
Letterman for guidance .
</item 10>

<item 11>
My Next Guest Needs No Introduction with David Letterman
`` David Letterman Returns To Television With Netflix Series '' . Deadline . Retrieved January 13 , 2018 . Jump up ^ `` David Letterman makes his return to
television on Netflix '' ( Press release ) . Hollywood , CA : Netflix . August 8 , 2017 . Retrieved August 8 , 2017 . Jump up ^ Hipes , Patrick ( January 5 ,
2018 ) . `` David Letterman 's Netflix Show To Bow January 12 With Barack Obama As First Guest '' . Deadline . Retrieved January 13 , 2018 . Jump up ^ Lewis ,
Hilary ( January 5 , 2018 ) . `` David Letterman 's Netflix Talk Show Sets Barack Obama as First Guest '' . The Hollywood Reporter . Retrieved January 13 , 2018
. Jump up ^ Stuever , Hank ( January 12 , 2018 ) . `` Review : Letterman sits down with Obama , but both men seem rusty and off their game '' . Washington Post
. Retrieved January 13 , 2018 .
</item 11>

<item 12>
My Next Guest Needs No Introduction with David Letterman
`` I Had a Paper Route Too '' Jay - Z April 6 , 2018 ( 2018 - 04 - 06 ) Cold open : None On - location segment : Letterman visits Shangri La Studio , speaks
with music producer Rick Rubin and listens to Madison Ryann Ward recording . 5 `` TBA '' Tina Fey May 4 , 2018 6 `` TBA '' Howard Stern May 31 , 2018 Reception
( edit ) The first season of My Next Guest Needs No Introduction has been met with a positive response from critics . On the review aggregation website Rotten
Tomatoes , the first season holds a 80 % approval rating with an average rating of 6.4 out of 10 based on 25 reviews . Metacritic , which uses a weighted
average , assigned the season a score of 70 out of 100 based on 13 reviews , indicating `` generally favorable reviews '' . References ( edit ) Jump up ^
Andreeva , Nellie ( August 8 , 2017 ) . `` David Letterman Returns To Television With Netflix Series '' . Deadline .
</item 12>

<item 13>
My Next Guest Needs No Introduction with David Letterman
Washington Post . Retrieved January 13 , 2018 . Jump up ^ Leight , Elias ( February 2 , 2018 ) . `` Paul Shaffer on Writing Letterman 's Netflix Theme Song &
the Value of Humor in Pop '' . Billboard . Retrieved February 9 , 2018 . Jump up ^ Carr , Mary Kate ( April 24 , 2018 ) . `` What 's on Netflix in May : The
best shows and movies to watch this month '' . Entertainment Weekly . Retrieved April 24 , 2018 . Jump up ^ Douglas , Nick ( April 24 , 2018 ) . `` Here 's What
's Coming And Going From Netflix In May 2018 '' . Lifehacker . Retrieved April 24 , 2018 . Jump up ^ `` My Next Guest Needs No Introduction With David Letterman
: Season 1 - Rotten Tomatoes '' . Rotten Tomatoes . Retrieved January 13 , 2018 .
</item 13>

<item 14>
My Next Guest Needs No Introduction with David Letterman
P.D. ( TBA ) Quicksand ( TBA ) Raising Dion ( TBA ) Ratched ( TBA ) The Dark Crystal : Age of Resistance ( TBA ) The Eddy ( TBA ) The Forgiving Earth ( TBA )
The Good Cop ( TBA ) The Green Beret 's Guide to Surviving the Apocalypse ( TBA ) The Haunting of Hill House ( TBA ) The Kominsky Method ( TBA ) The Order ( TBA
) The Politician ( TBA ) The Prince of Peoria ( TBA ) The Spy ( TBA ) The Witcher ( TBA ) Tidelands ( TBA ) Tuca & Bertie ( TBA ) Unbelievable ( TBA ) V - Wars
( TBA ) Wanderlust ( TBA ) Watership Down ( TBA ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 14>

<item 15>
My Next Guest Needs No Introduction with David Letterman
wikipedia.org/w/index.php?title=My_Next_Guest_Needs_No_Introduction_with_David_Letterman&oldid=838074810 '' Categories : 2010s American comedy television series
2018 American television series debuts David Letterman English - language television programs Netflix original programming Hidden categories : Pages using
infobox television with editor parameter Episode lists with unformatted air dates Talk Contents About Wikipedia Italiano Nederlands Português Edit links This
page was last edited on 24 April 2018 , at 19 : 28 . About Wikipedia
</item 15>

<item 16>
India's Next Superstars
Then after some leg pulling , the next set of guests was called in - ' ' Gyancho ' ' baba Aashish and Natasha . Natasha was handcuffed and blind - folded , and
then Karan and Aashish touched her with ice cubes , chocolate sauce , brush , balloon and other stuffs . Then was the turn of Aashish . Both of them sang item
songs like ' ' Oo la la , ' ' ' ' baby doll main sone di , ' ' kaate nahin katte yeh din yeh raat ' ' to make the game seductive . Finally Aashish won the gift
hamper . Episode 10 This episode was telecast on 06 Apr 2018 ( Friday ) on hotstar . The finale episode started with KJo and Rohit Shetty speculating about the
possibilities of different winners of this show . All the technicians were sad because the show was ending and they did n't have the next project in hand .
First set of guests were Harshvardhan , Natasha and Shruti . Karan Wahi showed the superstars their past and future via a Time Machine which was created by him
.
</item 16>

<item 17>
My Next Guest Needs No Introduction with David Letterman
Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo : La historia de Kate del Castillo Beyond Stranger Things Blazing Transfer
Student The Punisher Shot in the Dark Stretch Armstrong and the Flex Fighters She 's Gotta Have It Dark Wormwood The Toys That Made Us Since 2018 The End of the
F * * * ing World My Next Guest Needs No Introduction with David Letterman Trolls : The Beat Goes On ! Llama Llama The New Legends of Monkey Altered Carbon
Dirty Money Queer Eye First Team : Juventus The Joel McHale Show with Joel McHale Ugly Delicious B : The Beginning Flint Town Girls Incarcerated A.I.C.O. -
Incarnation - Nailed It ! On My Block Wild Wild Country Alexa & Katie The Mechanism Requiem Sword Gai : The Animation Lost Song Troy : Fall of a City The Boss
Baby : Back in Business Lost in Space Aggretsuko Spy Kids : Mission Critical The Letdown Luis Miguel Continuations Arrested Development ( season 4 , 2013 ) The
Killing ( season 4 , 2014 ) Star Wars : The Clone Wars ( season 6 ,
</item 17>

<item 18>
My Next Guest Needs No Introduction with David Letterman
Seuss ' Green Eggs and Ham ( 2018 ) Harvey Street Kids ( 2018 ) Hilda ( 2018 ) Insatiable ( 2018 ) Kingdom ( 2018 ) Kiss Me First ( 2018 ) Knights of the Zodiac
: Saint Seiya ( 2018 ) La Casa de las Flores ( 2018 ) Maniac ( 2018 ) The Ballad of Buster Scruggs ( 2018 ) The Epic Tales of Captain Underpants ( 2018 ) The
Umbrella Academy ( 2018 ) Carmen Sandiego ( 2019 ) Jinn ( 2019 ) Messiah ( 2019 ) Money Heist ( season 3 , 2019 ) Tales of the City ( 2019 ) Top Boy ( season 3
, 2019 ) The Last Kids on Earth ( 2019 ) Wizards ( 2019 ) Best Worst Weekend Ever ( TBA ) Chambers ( TBA ) Cursed ( TBA ) Dead to Me ( TBA ) Fast & Furious (
TBA ) Ghoul ( TBA ) Nightflyers ( TBA ) Norm Macdonald Has a Show ( TBA ) Paradise , P.
</item 18>

<item 19>
My Next Guest Needs No Introduction with David Letterman
Rotten Tomatoes . Retrieved January 13 , 2018 . Jump up ^ `` My Next Guest Needs No Introduction With David Letterman : Season 1 - Metacritic '' . Metacritic .
Retrieved January 13 , 2018 . External links ( edit ) Official website David Letterman Television hosting The David Letterman Show ( 1980 ) Late Night with
David Letterman ( 1982 -- 1993 ) Late Show with David Letterman ( 1993 -- 2015 ) My Next Guest Needs No Introduction with David Letterman ( 2018 ) Companies The
Letterman Foundation for Courtesy and Grooming Rahal Letterman Lanigan Racing Worldwide Pants Related Dorothy Mengering Netflix original series Current Since
2013 House of Cards Orange Is the New Black Since 2014 BoJack Horseman Since 2015 Unbreakable Kimmy Schmidt Chef 's Table Daredevil Grace and Frankie Residue
Sense8 Club de Cuervos Project Mc Dinotrux Narcos Master of None Jessica Jones F Is for Family Making a Murderer Real Rob Since 2016 Degrassi : Next Class
Fuller House Lego Friends : The Power of Friendship Flaked
</item 19>

<item 20>
My Next Guest Needs No Introduction with David Letterman
18 ) Lego Bionicle : The Journey to One ( 2016 ) Netflix Presents : The Characters ( 2016 ) Chelsea ( 2016 -- 17 ) Lady Dynamite ( 2016 -- 17 ) Hibana : Spark (
2016 ) Paranoid ( 2016 ) The Get Down ( 2016 -- 17 ) StoryBots Super Songs ( 2016 ) Haters Back Off ( 2016 -- 17 ) Roman Empire : Reign of Blood ( 2016 )
Gilmore Girls : A Year in the Life ( 2016 ) Captive ( 2016 ) White Rabbit Project ( 2016 ) Dirk Gently 's Holistic Detective Agency ( 2016 -- 17 ) Crazyhead (
2016 ) Chasing Cameron ( 2016 ) Edgar Rice Burroughs ' Tarzan and Jane ( 2017 ) We 're Lalaloopsy ( 2017 ) Disjointed ( 2017 -- 18 ) Five Came Back ( 2017 )
Girlboss ( 2017 ) The Keepers ( 2017 ) Gypsy ( 2017 ) Wet Hot American Summer : Ten Years Later (
</item 20>
=== END ITEM id=2b478d9a7d65aa90 ===

=== ITEM id=31e2f9605e68c927 ===
Gold sentences and facts:
Sentence 0:  It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
  Fact 0.0: This song is most known through the 1989 single by Kathy Mattea.
  Fact 0.1: The 1989 single by Kathy Mattea was released in conjunction with her album Willow in the Wind.
  Fact 0.2: This song was first recorded and released on the 1987 Don Williams album Traces.
  Fact 0.3: This song was also released in 1988 by Clark's husband on his album Old Friends.
Sentence 1: This is a detailed discography for American country music artist Don Williams.
  Fact 1.0: The discography is detailed.
  Fact 1.1: The discography is for American country music artist Don Williams.

Retrieved items:
<item 1>
Progressive country
Progressive country is a subgenre of country music developed in the early 1970s.

 In the late 1960s and early 1970s, mainstream country music was dominated by the slick Nashville sound and the rock-influenced Bakersfield sound of artists
like Merle Haggard.

 A new generation of country artists emerged, influenced by contemporary rock music, singer-songwriters such as Bob Dylan, and the liberal politics of the 1960s
counterculture.
</item 1>

<item 2>
Can We Talk
"Can We Talk" is a song recorded by American R&B singer Tevin Campbell and composed and produced by Babyface.

 It was the first single to be released from his double platinum second release "I'm Ready".

 The song hit top ten on the pop charts peaking at number nine on the "Billboard" Hot 100 and spent a total of three weeks at number one on the US R&B chart.

 It sold 500,000 copies and earned a gold certification from the Recording Industry Association of America.

 The song was also Nominated for a Grammy Award for Best Rhythm & Blues Vocal Performance - Male.

 It was also nominated and later won the Soul Train Music Award for Best R&B/Soul Single - Male ("Can We Talk").

 Cover versions of the hit song have been done by The Whispers, Sanchez, and Kirk Whalum (on his 2005 album "Kirk Whalum Performs the Babyface Songbook").

 The song was later covered by British boyband Code Red in 1996, for their debut album "Scarlet" and was released as the album's lead single becoming a modest
hit and reaching #1 in Asia.
</item 2>

<item 3>
Hate to See Your Heart Break
"Hate to See Your Heart Break" is a song by American rock band Paramore, recorded for their 2013 self-titled fourth album "Paramore".

 It was re-recorded to feature vocals by Joy Williams (formerly of The Civil Wars) for the 2014 deluxe edition of the album, the first time Paramore has
collaborated with another artist or group on a studio recording.
</item 3>

<item 4>
Cedric Myton
Many years later the English group "The Beat" released "Heart Of The Congos" on their own "Go-Feat" label, as did the company "Blood And Fire", and "Heart Of
The Congos" was a big success,and rightly so, however it has to be said that had the album been released when it was first recorded it would have been a massive
success.

 Instead it was released initially in very limited numbers on Lee Perry's "Black Art" label and Perry re-mixed the album adding various external sounds, such as
"cow Horns" provided by the barritoned Burnett.

 They recorded the album "Heart of the Congos", with Lee Perry at the controls, producing what is widely considered one of the great classics of reggae.

 Later Myton pursued a solo career.

 After some time, the Congos reformed and recorded an album titled, "Back in the Black Ark".

 The group toured as well, appearing at music festivals such as the 2012 Rototom Sunsplash.
</item 4>

<item 5>
Can't Help Myself
"Can't Help Myself" is the first single released by the Australian synthpop/rock band Flowers, later known as Icehouse.

 It was released in May 1980 as a 7" vinyl single on independent label, Regular Records, five months ahead of debut album "Icehouse".

 A 10" vinyl single was released in July and had a cover depicting individual images of band members diagonally across the band's name and the single's title
(see infobox at right middle).

 It peaked at #10 on the Australian Singles Charts.
</item 5>

<item 6>
Soul to Preach To
"Soul to Preach To" is the first single released from Fuel's album "Puppet Strings".

 It is also the first single released featuring original lead singer Brett Scallions since Fuel's 2003 studio album "Natural Selection".
</item 6>

<item 7>
Night Is Fallin' in My Heart
"Night Is Fallin' in My Heart" is a song written by Dennis Linde.

 The song was first recorded by Country music artist J.P. Pennington for his 1991 album, "Whatever It Takes".

 It was later recorded and released as a single in October 1994 by American country music group Diamond Rio.

 It was the second single released from their third album, "Love a Little Stronger".

 It peaked at number 9 in the United States, and number 6 in Canada.
</item 7>

<item 8>
Come On (Earl King song)
"Come On" (often called "Let the Good Times Roll") is a song written by New Orleans rhythm and blues artist Earl King.

 He first recorded the song as "Darling Honey Angel Child" in 1960 for the Ace Records subsidiary Rex.

 Later that year, he recorded it as a two-part song for Imperial Records using some new lyrics.

 Retitled "Come On", it was released in 1960 with "Come On - Part I” as the A-side backed with “Come On - Part II” (Imperial 5713).
</item 8>

<item 9>
Every Beat of My Heart (song)
"Every Beat of My Heart" is a rhythm and blues song by Johnny Otis.

 It was first recorded in 1954 by his group, The Royals (later to be known as The Midnighters).

 In 1961 Gladys Knight & the Pips recorded the song for their debut single on the Vee-Jay label.

 Credited to The Pips, it was the first of eleven releases by the group to make it to number one on the R&B/soul chart.

 It was also the group's first top ten on the "Billboard" Hot 100.

 "Every Beat of My Heart" was first recorded for the Huntom label, who later sold the master to Vee-Jay.

 At the time of the song's release, The Pips were on the Fury label where they re-recorded the song without piano.

 In an unusual occurrence, the Fury recording of the song also made the top twenty on the R&B Sides chart and also made the Hot 100.
</item 9>

<item 10>
The material covers country, country-rock, folk-rock and bluegrass artists and releases. Oak Ridge Boys’ 2009 *The Boys Are Back* marked a return to secular
country, led by a White Stripes cover. Richie Furay helped form Buffalo Springfield and Poco, later joining the Souther–Hillman–Furay Band; Poco’s debut
featured his “Pickin’ Up the Pieces.” Other subjects include Buffalo Springfield’s final album, the Lonesome Pine F
</item 10>

<item 11>
Hjärtats trakt
Hjärtats trakt was released on 20 April 1993 and is a compilation album from Swedish pop artist Per Gessle.

 The album includes songs taken from Gessle's solo albums "Per Gessle" and "Scener".

 It was also released under license by the British record company Pickwick and it is the only Gessle album released by another label than EMI.

 In 1998 the album was re-released by the Dutch record company Disky Communications B.V. which is a subsidiary of EMI.
</item 11>

<item 12>
The entries cover songs and recordings spanning R&B, rock, pop, and folk. Highlights include Johnny Otis’s 1958 “Willie and the Hand Jive” (US #9), later
covered by Eric Clapton (#26) and George Thorogood; Van Halen’s “Finish What Ya Started,” co-written overnight by Eddie Van Halen and Sammy Hagar; and Johnny
Otis’s “Every Beat of My Heart,” later a major hit for the Pips.
</item 12>

<item 13>
Refugees of the Heart
Refugees of the Heart is the sixth solo studio album by Steve Winwood, released in 1990.

 The album contained the hit single, "One and Only Man", which topped the Mainstream Rock Tracks chart and saw the return of former Traffic bandmate Jim Capaldi
to Winwood's songwriting team.

 By coincidence, a Traffic reunion followed in 1994.

 Because of that collaboration, Winwood would not record another solo album until late 1997.

 Also "I Will Be Here" and "Another Deal Goes Down" were released as singles.

 Winwood stated about the closing track, “In The Light Of Day”: 'When Will and I wrote the song (.

.)

 it was our idea of what Nelson Mandela's dream was, while he was in prison.

 It was really just a fantasy of ours, but that’s what we based the song on.'
</item 13>

<item 14>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 14>

<item 15>
Where Do You Go (Cher song)
"Where Do You Go" is a song written by Sonny Bono.

 It was released as the first single by Cher in the later quarter of 1965 for her second album "The Sonny Side of Cher".

 It fell short of the "Billboard" Hot 100's top 20, but still earned Cher a moderate success, by reaching the Top 40.

 It was followed by the U.S. #2 smash hit "Bang Bang (My Baby Shot Me Down)" which saw a release early the following year.

 It was a bigger hit in Canada, where it reached #5 on the singles chart.
</item 15>

<item 16>
Profiles cover pop, R&B, country, and rock releases: Tevin Campbell’s Grammy-nominated “Can We Talk” topped the US R&B chart; Steve Winwood’s “Back in the High
Life Again” reached No. 1 Adult Contemporary, while *Refugees of the Heart* featured a chart-topping rock single. Other highlights include LeAnn Rimes’s
“Looking Through Your Eyes,” Westlife’s UK No. 1 debut “Swear It Again,” and Mar
</item 16>

<item 17>
The selections survey music history across patriotic songs and anthem protests; reggae, country, jazz, rock, pop, R&B, and electronic music; and radio programs,
awards, and chart milestones. They profile artists including Cedric Myton, Florence Welch, Steve Winwood, and George Thorogood, and highlight releases by IU,
S.H.E, BT, Icehouse, and others. Notable achievements include Grammy and award wins, platinum and multi-million sales, chart-topping singles,
</item 17>

<item 18>
The entries cover diverse music milestones: Marc Ribot’s 2005 Albert Ayler tribute, *Spiritual Unity*; comic duo Collins & Harlan, whose 1916 recording helped
introduce “jas,” precursor to “jazz”; and reggae singer Cedric Myton, a Royal Rasses and Congos member whose voice features on *Humanity* and *Heart of the
Congos*. They also describe early Dean Martin, Chico Hamilton, Shelly Manne, and Maynard
</item 18>

<item 19>
The entries cover albums and songs across pop, dance, and rock: Marc Lavoine’s successful 2005 album *L’Heure d’été*; Axelle Red’s 1993 signature hit
“Sensualité”; Lynsey de Paul’s 1994 album *Just a Little Time*, mixing re-recorded hits and new songs; Total Contrast’s 1985 U.S. dance-chart No. 1 “Takes a
Little Time”; Amy Grant’s 1997
</item 19>

<item 20>
Streets of Heaven (song)
"Streets of Heaven" is a song co-written and recorded by Australian country music artist Sherrié Austin.

 It was released in June 2003 as the first single and title track from her album "Streets of Heaven".

 Austin wrote the song with Paul Duncan and Al Kasha.
</item 20>
=== END ITEM id=31e2f9605e68c927 ===

=== ITEM id=565150c14af5bd14 ===
Gold sentences and facts:
Sentence 0: Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.
  Fact 0.0: Aleksandr Ivanovsky lived from 1881 to 1968.
  Fact 0.1: Aleksandr Ivanovsky was a Russian screenwriter.
  Fact 0.2: Aleksandr Ivanovsky was a Russian film director.
  Fact 0.3: Aleksandr Ivanovsky worked during the Soviet era.
Sentence 1: Arthur Lubin (July 25, 1898 – May 12, 1995) was an American film director and producer who directed several "Abbott & Costello" films, "Phantom of the Opera" (1943), the "Francis the Talking Mule" series and created the talking-horse TV series "Mister Ed".
  Fact 1.0: Arthur Lubin was born on July 25, 1898.
  Fact 1.1: Arthur Lubin died on May 12, 1995.
  Fact 1.2: Arthur Lubin was an American film director.
  Fact 1.3: Arthur Lubin was an American producer.
  Fact 1.4: Arthur Lubin directed several 'Abbott & Costello' films.
  Fact 1.5: Arthur Lubin directed 'Phantom of the Opera', released in 1943.
  Fact 1.6: Arthur Lubin directed the 'Francis the Talking Mule' series.
  Fact 1.7: Arthur Lubin created the talking-horse TV series 'Mister Ed'.

Retrieved items:
<item 1>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 1>

<item 2>
Aleksandra Sokolovskaya
Aleksandra Lvovna Sokolovskaya (Russian: Александра Львовна Соколовская ; 1872 – c. 1938) was a Russian Marxist revolutionary and Leon Trotsky's first wife.

 She perished in the Great Purges no earlier than 1938.
</item 2>

<item 3>
Vladimir Bazarov
Vladimir Alexandrovich Bazarov ( Влади́мир Алекса́ндрович База́ров; 1874–1939) was a Russian Marxist revolutionary, journalist, philosopher, and economist, born
Vladimir Alexandrovich Rudnev.

 Bazarov is best remembered as a pioneer in the development of economic planning in the Soviet Union.
</item 3>

<item 4>
Pyotr Ilyich Tchaikovsky
Pyotr Ilyich Tchaikovsky ( ; Russian: Пётр Ильи́ч Чайко́вский ; 25 April/7 May 1840 – 25 October/6 November 1893), often anglicized as Peter Ilich Tchaikovsky,
was a Russian composer of the romantic period, some of whose works are among the most popular music in the classical repertoire.

 He was the first Russian composer whose music made a lasting impression internationally, bolstered by his appearances as a guest conductor in Europe and the
United States.

 Tchaikovsky was honored in 1884, by Emperor Alexander III, and awarded a lifetime pension.
</item 4>

<item 5>
Vladimir Danilevich
Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who
successfully worked as the film director, the screenwriter, the art director and the animator.
</item 5>

<item 6>
Vladimir Arnold
Vladimir Igorevich Arnold (alternative spelling Arnol'd, Russian: Влади́мир И́горевич Арно́льд , 12 June 1937 – 3 June 2010) was a Soviet and Russian
mathematician.

 While he is best known for the Kolmogorov–Arnold–Moser theorem regarding the stability of integrable systems, he made important contributions in several areas
including dynamical systems theory, catastrophe theory, topology, algebraic geometry, symplectic geometry, differential equations, classical mechanics,
hydrodynamics and singularity theory, including posing the ADE classification problem, since his first main result—the solution of Hilbert's thirteenth problem
in 1957 at the age of 19.
</item 6>

<item 7>
Semyon Aranovich Gershgorin
Semyon Aronovich Gershgorin (August 24, 1901 – May 30, 1933) was a Soviet (born in Pruzhany, Belarus, Russian Empire) mathematician.

 He began as a student at the Petrograd Technological Institute in 1923, became a Professor in 1930, and was given an appointment at the Leningrad Mechanical
Engineering Institute in the same year.

 His contributions include the Gershgorin circle theorem.
</item 7>

<item 8>
Matvey Skobelev
Matvey Ivanovich Skobelev (Russian: Матве́й Ива́нович Ско́белев ; November 9, 1885, Baku – July 29, 1938, Moscow) was a Russian Marxist revolutionary and
politician.
</item 8>

<item 9>
Vladimir Ashkenazy
Vladimir Davidovich Ashkenazy (Russian: Влади́мир Дави́дович Ашкена́зи , "Vladimir Davidovich Ashkenazi"; born 6 July 1937) is an internationally recognized
solo pianist, chamber music performer, and conductor.

 He is originally from Russia and has held Icelandic citizenship since 1972.

 He has lived in Switzerland since 1978.

 Ashkenazy has collaborated with well-known orchestras and soloists.

 In addition, he has recorded a large storehouse of classical and romantic works.

 His recordings have earned him five Grammy awards plus Iceland's Order of the Falcon.
</item 9>

<item 10>
Vladimir Semenikhin
Vladimir Anatolievich Semenikhin (born August 31, 1967) is a Russian businessman, philanthropist, art collector and honorary consul.

 Semenikhin is the president of the Ekaterina Cultural Foundation, Chairman of the board of directors at Stroyteks Group of companies and the Honorary Consul of
Kazakhstan in the Principality of Monaco.
</item 10>

<item 11>
Arthur Lubin
Arthur Lubin (July 25, 1898 – May 12, 1995) was an American film director and producer who directed several "Abbott & Costello" films, "Phantom of the Opera"
(1943), the "Francis the Talking Mule" series and created the talking-horse TV series "Mister Ed".

 A prominent director for Universal Pictures in the 1940s and 1950s, he is perhaps best known today as the man who gave Clint Eastwood his first contract in
film.
</item 11>

<item 12>
Anatoly Lunacharsky
Anatoly Vasilyevich Lunacharsky (Russian: Анато́лий Васи́льевич Лунача́рский , , 23 November [O.S. 11 November] 1875 – 26 December 1933) was a Russian Marxist
revolutionary and the first Soviet People's Commissar of Education responsible for culture and education.

 He was active as an art critic and journalist throughout his career.
</item 12>

<item 13>
A Successful Failure
A Successful Failure (1934) is an American film directed by Arthur Lubin.

 It was Lubin's first movie as director.
</item 13>

<item 14>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 14>

<item 15>
Anatoly Maltsev
Anatoly Ivanovich Maltsev (also: Malcev, Mal'cev; Russian: Анато́лий Ива́нович Ма́льцев; 27 November N.S./14 November O.S. 1909, Moscow Governorate – 7 June
1967, Novosibirsk) was born in Misheronsky, near Moscow, and died in Novosibirsk, USSR.

 He was a mathematician noted for his work on the decidability of various algebraic groups. Malcev algebras (generalisations of Lie algebras) are named after
him.
</item 15>

<item 16>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 16>

<item 17>
Alexander Artemev
Alexander Vladimirovich "Sasha" Artemev (Russian: Александр Владимирович "Саша" Артемьев , Belarusian: Аляксандр Уладзіміравіч Арцем'еў ; born August 29, 1985)
is a retired American artistic gymnast.

 Artemev was a member of the bronze medal-winning U.S. team at the 2008 Olympic Games.

 He is the 2006 all-around U.S. national champion.

 Known for his ability on pommel horse, he is the 2007 and 2008 U.S. national champion on the pommel horse and won the bronze medal on the event at the 2006
World Championships.
</item 17>

<item 18>
Lev Kuleshov
Lev Vladimirovich Kuleshov (Russian: Лев Влади́мирович Кулешо́в ; 13 January [O.S. 1 January] 1899 – 29 March 1970) was a Russian and Soviet filmmaker and film
theorist, one of the founders of the world's first film school, the Moscow Film School.

 He was given the title People's Artist of the RSFSR in 1969.

 He was intimately involved in development of the style of film making known as Soviet montage, especially it's psychological underpinning, including the use of
editing and the cut to emotionally influence the audience, a principle known as the Kuleshov effect.

 He also developed the theory of creative geography, which is the use of the action around a cut to connect otherwise disparate settings into a cohesive
narrative.
</item 18>

<item 19>
Richard Lund
Richard Lund (9 July 1885 – 27 September 1960) was a Swedish film and theatre actor.

 He made his stage debut at Stora Teatern in Gothenburg in 1904 and later appeared in 73 films between 1912 and 1952, making his most important roles during the
silent film era.

 Among his best-known roles is that of Sir Archie in Mauritz Stiller's "Sir Arne's Treasure" (1919).

 He was the most prominent "first lover" of Swedish film during his heyday.
</item 19>

<item 20>
Aleksei Petrenko
Aleksei Vasilyevich Petrenko (Russian: Алексей Васильевич Петренко ; 26 March 1938 – 22 February 2017) was a Soviet and Russian film and stage actor.

 He played Grigori Rasputin in the Elem Klimov's historical drama
</item 20>
=== END ITEM id=565150c14af5bd14 ===
