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

=== ITEM id=e82e44b7bd24e7e1 ===
Gold sentences and facts:
Sentence 0: 'aba], a Guarani word that means "what gives strength to the Indian") is used for the infusions of the bark of a number of trees native to Brazil.
  Fact 0.0: A Guarani word, written in the source as 'aba], means 'what gives strength to the Indian'.
  Fact 0.1: The Guarani word is used for the infusions of the bark of a number of trees native to Brazil.
Sentence 1: Guarani ( or ), specifically the primary variety known as Paraguayan Guarani (endonym "avañe'ẽ" ] 'the people's language'), is an indigenous language of South America that belongs to the Tupi–Guarani family of the Tupian languages.
  Fact 1.0: Guarani specifically refers to the primary variety known as Paraguayan Guarani.
  Fact 1.1: Paraguayan Guarani has the endonym avañe'ẽ, meaning 'the people's language'.
  Fact 1.2: Guarani is an indigenous language of South America.
  Fact 1.3: Guarani belongs to the Tupi–Guarani family of the Tupian languages.

Retrieved items:
<item 1>
Aulacodes templalis
Aulacodes templalis is a moth in the Crambidae family.

 It was described by Schaus in 1906.

 It is found in Brazil.
</item 1>

<item 2>
Guarani language
Guarani ( or ), specifically the primary variety known as Paraguayan Guarani (endonym "avañe'ẽ" ] 'the people's language'), is an indigenous language of South
America that belongs to the Tupi–Guarani family of the Tupian languages.

 It is one of the official languages of Paraguay (along with Spanish), where it is spoken by the majority of the population, and where half of the rural
population is monolingual.

 It is spoken by communities in neighboring countries, including parts of northeastern Argentina, southeastern Bolivia and southwestern Brazil, and is a second
official language of the Argentine province of Corrientes since 2004; it is also an official language of Mercosur.
</item 2>

<item 3>
Styrax vilcabambae
Styrax vilcabambae (syn.

 "Pamphilia vilcabambae" D.R.Simpson) is a species of flowering plant in the genus "Styrax" and the family Styracaceae.

 It is endemic to Peru.
</item 3>

<item 4>
Xanthosoma
Xanthosoma is a genus of flowering plants in the arum family, Araceae.

 The genus is native to tropical America but widely cultivated and naturalized in other tropical regions.

 Several are grown for their starchy corms, an important food staple of tropical regions, known variously as "malanga", "otoy", "otoe", cocoyam (or new
cocoyam), "tannia", "tannier", "yautía", "macabo", "ocumo", "macal", "taioba", "dasheen", "quequisque", "ʻ ape" and (in Papua New Guinea) as Singapore taro
("taro kongkong").

 Many other species (including especially "X. roseum") are used as ornamental plants, and in popular horticultural literature are known as ‘ape or elephant ear
(from the purported resemblance of the leaf to an elephant's ear), although the latter name is sometimes also applied to members with similar appearance and
uses in the closely related genera "Caladium", "Colocasia" (i.e., taro), and "Alocasia".
</item 4>

<item 5>
Achomawi
In anthropology, Achomawi (also Achumawi, Ajumawi and Ahjumawi) are the northerly nine (out of eleven) bands of the Pit River tribe of Native Americans who
lived in what is now northeastern California in the United States.

 These nine autonomous bands (also called "tribelets") of the Pit River Indians spoke various dialects of one common language, and the other two bands spoke
dialects of a related language, called Atsugewi.

 The name "Achomawi" means river dwelling (from ajumma, "river") and the band historically inhabited the Fall River Valley and the Pit River from the south end
of Big Valley Mountains, westerly to Pit River Falls.
</item 5>

<item 6>
Amaruk Kayshapanta
Amaruk Caizapanta Anchapacxi (Quito, January 30, 1970), whose stage name is Amaruk Kayshapanta.

 Is an Ecuadorian multidisciplinary artist, known in Spain and Ecuador for his artistic and humanistic trajectory in favor of the Human Rights of Immigration in
Spain.

 Named as the "Chasqui de Oro" (In the VI Race and hike "El Chasqui-NY).

 Received the award as "Cultural Ambassador of the Andes-Mushuk Nina 2014 (Third Edition)", for rescuing the traditions and culture of the Andes for the
Indigenous Organizations of Peru, Bolivia based in Ecuador.

 He obtained the prize "100 Latinos Madrid", by the Community of Madrid, in recognition of their non-profit altruistic and cultural work for the benefit of
foreign immigrants in Spain.

 Known for his role in the TV series "Hospital Central" in which he gave life to the character "Edgar".

 His Philosophy "Amawtica Amarukiana Desestructuration" brings to the contemporary world the Philosophical study of the Andean Worldview, a spiritual legacy of
transformation and balance for the awakening of a collective conscience.
</item 6>

<item 7>
Pagode (music)
Pagode is a type of Brazilian country-folk traditional style of music.

 It's also known as Cipó Preto (black liana), Pagode caipira (rural pagode) or Pagode sertanejo (folk pagode).

 Sertanejo means anything that comes from the back-country, outback or simply the countryside.

 This style of music was pioneered by musicians Tião Carreiro and Lourival dos Santos in the late 1950s, when they fused the "Coco" and "Calango de roda"
rhythms.

 Although other instruments can be added, it is much characterized by its simple, acoustic approach, with the use of just one or two viola guitars, often
accompanied by an acoustic guitar and, at times, a light percussion section.

 A structural feature commonly used in this genre is the alternation of verses sung with the accompaniement of a classical guitar, with solos of viola caipira.

 Pieces can be entirely instrumental or have one or two singers, usually: when there are two lead vocals (that can be men, women or a combination), they sing
together on a steady interval.
</item 7>

<item 8>
Chiribaya Dog
Its original name is unknown.

 (It has been referred to more ambiguously by the term "perro Peruano " or "perro del Perú " ('Peruvian dog', 'dog of Peru'), but this has also been applied to
an extant but ancient hairless variety, referred to in more detail as "perro sin pelo del Perú", 'hairless dog of Peru', or the Peruvian hairless dog, a
favorite in South American dog shows.)
</item 8>

<item 9>
Marsh deer
The marsh deer ("Blastocerus dichotomus") is the largest deer species from South America reaching a length of 2 m and a shoulder height of 1.2 m .

 It is found in Argentina, Bolivia, Peru, Brazil, Uruguay and Paraguay.

 Formerly found in much of tropical and subtropical South America, it ranged east of the Andes, south from the Amazon rainforest, west of the Brazilian Atlantic
rainforest and north of the Argentinian Pampa.

 Today it is largely reduced to isolated populations at marsh and lagoon zones in the Paraná, Paraguay, Araguaia and Guapore river basins.

 Small populations also occur in the southern Amazon, including Peru where protected in Bahuaja-Sonene National Park.

 It is listed as a vulnerable species by the IUCN and on CITES Appendix I.
</item 9>

<item 10>
Catuaba
The name catuaba (pronounced [ka.two.

'aba], a Guarani word that means "what gives strength to the Indian") is used for the infusions of the bark of a number of trees native to Brazil.

 The most widely used barks are derived from the trees "Trichilia catigua" and "Erythroxylum vaccinifolium".

 Other catuaba preparations use the bark of trees from the following genera or families: "Anemopaegma", "Ilex", "Micropholis", "Phyllanthus", "Secondatia",
"Tetragastris" and species from the Myrtaceae.
</item 10>

<item 11>
Cora language
Cora is an indigenous language of Mexico of the Uto-Aztecan language family.

 It is spoken by the ethnic group that is widely known as the Cora but who refer to themselves as "Naáyarite".

 The Cora inhabit the northern sierra of the Mexican state Nayarit which is named after its indigenous inhabitants.

 Cora is a Mesoamerican language and shows many of the traits defining the Mesoamerican Linguistic Area.

 Under the General Law of Linguistic Rights of the Indigenous Peoples it is recognized as a "national language" along with 62 other indigenous languages and
Spanish which have the same "validity" in Mexico .
</item 11>

<item 12>
Indigenous language
An indigenous language or autochthonous language is a language that is native to a region and spoken by indigenous people, often reduced to the status of a
minority language.

 This language would be from a linguistically distinct community that has been settled in the area for many generations.

 Indigenous languages are not necessarily national languages, and the reverse is also true.
</item 12>

<item 13>
Ovambo people
The Ovambo people, also called Aawambo, Ambo, Aawambo (Ndonga) or Ovawambo (Kwanyama), are a Southern African tribal ethnic group.

 They are the largest ethnic group of Namibia, found in its northern regions and more often called Ovambo.

 They are also found in southern Angolan province of Cunene where the name Ambo is more common.

 The Ovambo consist of a number of kindred Bantu ethnic tribes who inhabit what was formerly called Owamboland.

 Accounting for about fifty percent of the Namibian population, the Ovambo are its largest ethnic group.

 In Angola, they are a minority, accounting for about two percent of the total Angolan population.
</item 13>

<item 14>
Cabécar language
The Cabécar language is an indigenous American language of the Chibchan language family which is spoken by the Cabécar people in Costa Rica.

 Specifically, it is spoken in the inland Turrialba Region of the Cartago Province.

 80% of speakers are monolingual; as of 2007, it is the only indigenous language in Costa Rica with monolingual adults.

 The language is also known by its dialect names Chirripó, Estrella, Telire, and Ujarrás.
</item 14>

<item 15>
San Antonio River (South America)
The San Antonio River (Spanish, Río San Antonio, Portuguese, Rio Santo Antônio; also called San Antonio Guazú) is a tributary of the Iguazu River.

 The San Antonio River forms the border between Misiones Province in Argentina and Paraná State in Brazil.

 South of the San Antonio's source near Barracão, the international border continues south along the Pepiri-Guazu River, which forms the border between Misiones
Province and Santa Catarina State.
</item 15>

<item 16>
Chiribaya Dog
The Chiribaya Dog (Spanish: "perro Chiribaya" ) or Peruvian shepherd dog ("perro pastor Peruano ") was a pre-Columbian breed of dog from the southwest of Peru,
identified by the 42 mummies discovered by anthropologist Sonia Guillén Oneglio in the Ilo District, Moquegua Region, on the south coast of Peru.

 It has been established that it was a llama herding dog.

 The dogs were not only an important part of the social structure of the ancient Peruvians, but they received special treatment after death as well.

 The dog variety has been referred to in various Spanish-language documentaries under different terms, such as "el perro pastor Chribaya" ('the Chiribaya
shepherd dog') and "pastor Peruano " ('Peruvian shepherd'), though the ancient Peruvians did not keep sheep.

 Its original name is unknown.
</item 16>

<item 17>
Maléku language
The Maléku Jaíka language, also called Guatuso, Watuso-Wétar, and Guetar, is an indigenous language of north central Costa Rica.

 It is a Chibchan language and Votic language spoken by around 300 to 750 indigenous Maléku people.

 This language is considered to be endangered according to The Endangered Languages Project.

 Corobicí is possibly a dialect.
</item 17>

<item 18>
Chiguata District
Chiguata is a district located in the Arequipa province, 30 km away from the city of Arequipa, Peru, on the slopes of the volcano Pikchu Pikchu (where at its
summit pre-Inca worshipped remains and artifacts have been found).

 The name "chiguata" comes from the Quechua words "chiri" meaning "cold" and "wata" meaning "year" (cold all year).

 Ancient Chiguata was inhabited by the local natives until the arrival of Spanish influence in charge of the emissary Diego Hernández de Córdova in 1540.

 Soon after, the construction of a small plaza was initiated, and according to the Dominican religious order and local sources, the plaza's "Templo del Espíritu
Santo" ("Sacred Spirit temple") along with its domes and lateral cover was not begun until 1739.

 The design of the temple is quite interesting, with two angels in feathered nightwear and their arms lifted vertically, separated by twelve fringes of
rectangular flowers which add to the whole decoration of the temple.
</item 18>

<item 19>
Mazahua language
The Mazahua language is an indigenous language of Mexico, spoken in the country's central states by the ethnic group that is widely known as the Mazahua but
calls itself the Hñatho.

 It is a Mesoamerican language and has many of the traits of the Mesoamerican Linguistic Area.

 In 2003, along with some 62 other indigenous languages, it was recognised by a statutory law of Mexico (General Law of Linguistic Rights of the Indigenous
Peoples) as an official language in the Federal District and the other administrative divisions in which it is spoken, and on an equal footing with Spanish.

 The largest concentration of Mazahua is found in the municipality of San Felipe del Progreso, State of México, near Toluca.
</item 19>

<item 20>
Umba River (Tanzania)
The Umba River is located in northeastern Tanzania in Tanga Region.

 It rises in Schageiuforest (Shagayu) in the West Usambara Mountains at 2,000 m altitude and flows on the north side of the mountain range to the east.

 At Lelwa it empties the Mbalamu River, which comes from the extreme north of the Usambara Mountains, and the Mglumi River into the Umba.

 Just before the Umba flows into the Indian Ocean, it crosses the border to Kenya.

 The mouth itself marks the most eastern point on the border between Tanzania and Kenya, which was largely made in a straight line to the northwest towards Lake
Victoria in the 19th Century.

 On the upper reaches of the river in the mid-1960s rich deposits of precious stones, including sapphires and Spessartine, were discovered.

 Also on the river is the Umba River Game Reserve, a wildlife reserve that includes along with the Mkomazi Game Reserve, about 2,600 km².
</item 20>
=== END ITEM id=e82e44b7bd24e7e1 ===

=== ITEM id=d219d2ed42f13d26 ===
Gold sentences and facts:
Sentence 0: The Straight Story is a 1999 internationally co-produced biographical road drama film directed by David Lynch.
  Fact 0.0: The Straight Story is a 1999 film.
  Fact 0.1: The Straight Story is internationally co-produced.
  Fact 0.2: The Straight Story is a biographical road drama film.
  Fact 0.3: The Straight Story was directed by David Lynch.
Sentence 1: Frozen is a 2013 American 3D computer-animated musical fantasy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.
  Fact 1.0: Frozen is a 2013 film.
  Fact 1.1: Frozen is American.
  Fact 1.2: Frozen is a 3D computer-animated film.
  Fact 1.3: Frozen is a musical fantasy film.
  Fact 1.4: Frozen was produced by Walt Disney Animation Studios.
  Fact 1.5: Frozen was released by Walt Disney Pictures.

Retrieved items:
<item 1>
The Barbie Diaries
The Barbie Diaries is a 2006 motion capture film featuring popular Mattel character Barbie, and directed by Eric Fogel (the director of My Scene films).

 It is part of the "Barbie" film series featuring the voice of Kelly Sheridan as Barbie, and Skye Sweetnam as the singing Barbie.

 By the Curious Pictures's Movie.

 This is the last Barbie film made by Lionsgate before Barbie film series was sold to Universal.
</item 1>

<item 2>
Toy Story 3
Toy Story 3 is a 2010 American 3D computer-animated comedy-drama film produced by Pixar Animation Studios for Walt Disney Pictures.

 It is the third installment in Pixar's "Toy Story" series, and the sequel to 1999's "Toy Story 2".

 It was directed by Lee Unkrich, the editor of the first two films and the co-director of "Toy Story 2", written by Michael Arndt, while Unkrich wrote the story
along with John Lasseter and Andrew Stanton, respectively director and co-writer of the first two films.

 The plot focuses on the toys Woody, Buzz Lightyear, and their friends dealing with an uncertain future as their owner, Andy, prepares to leave for college.
</item 2>

<item 3>
The Polar Bears
The Polar Bears is a 2012 3D computer animated short film presented by The Coca-Cola Company, produced by Ridley Scott, written by David Reynolds, and directed
by John Stevenson.

 The film features the voices of Lin-Manuel Miranda, Armie Hammer, Jonathan Adams, and Megyn Price.

 The film is based on Coca-Cola's iconic polar bears and was released on the company's website and YouTube channel on December 31, 2012.
</item 3>

<item 4>
Titan A.E.
Titan A.E. is a 2000 American animated science fiction film directed by Don Bluth and Gary Goldman.

 Its title refers to the spacecraft central to the plot, with "A.E." meaning "After Earth".

 It stars Matt Damon, Bill Pullman, John Leguizamo, Nathan Lane, Janeane Garofalo and Drew Barrymore.

 The film's animation technique combines traditional hand-drawn animation and extensive use of computer generated imagery.

 Its working title was "Planet Ice".

 It was theatrically released on June 16, 2000, by 20th Century Fox and was the final film for Fox Animation Studios.

 The film grossed $36.8 million on a $75–$90 million budget, making a $100-million loss for the studio.
</item 4>

<item 5>
The Blizzard (1923 film)
The Blizzard is a 1923 Swedish drama film directed by Mauritz Stiller, starring Einar Hanson, Mary Johnson, Pauline Brunius and Hugo Björne.

 The film's original Swedish title is Gunnar Hedes saga, which means "The story of Gunnar Hede".

 The narrative revolves a student who tries to save his family's mansion which is facing bankruptcy.

 The film is loosely based on the Selma Lagerlöf novel "The Tale of a Manor".
</item 5>

<item 6>
Cool and the Crazy
Cool and the Crazy is a 1994 American drama film written and directed by Ralph Bakshi and starring Jared Leto and Alicia Silverstone.

 The story revolves around an unhappily married couple in the late 1950s who both lead separate affairs.

 The film was Bakshi's first feature-length live-action film, being primarily known as a director of animated films which heavily utilize live-action sequences,
such as "Fritz the Cat", "Heavy Traffic", "Wizards", "American Pop" and "The Lord of the Rings".
</item 6>

<item 7>
A Star Is Born (1976 film)
A Star Is Born is a 1976 American musical drama film telling the story of a young woman, played by Barbra Streisand, who enters show business, and meets and
falls in love with an established male star, played by Kris Kristofferson, only to find her career ascending while his goes into decline.

 It is a remake of two earlier versions – the 1937 version was a drama starring Janet Gaynor and Fredric March, and the 1954 version was a musical starring Judy
Garland and James Mason.

 It will be remade for a third time in 2018 starring Stefani Germanotta and Bradley Cooper.
</item 7>

<item 8>
Film genre
A film genre is a motion picture category based on similarities in either the narrative elements or the emotional response to the film (namely, serious, comic,
etc.).

 Most theories of film genre are borrowed from literary genre criticism.

 The basic genres include fiction and documentary, from which subgenres have emerged, such as docufiction and docudrama.

 Other subgenres include the courtroom and trial-focused drama known as the legal drama.

 Types of fiction which may seem unrelated can also be combined to form hybrid subgenres, such as the melding of horror and comedy in the "Evil Dead" films.

 Other popular combinations are the romantic comedy and the action comedy film.
</item 8>

<item 9>
Fire and Ice (1983 film)
Fire and Ice is a 1983 American adult animated epic high fantasy adventure film directed by Ralph Bakshi.

 The film, a collaboration between Bakshi and Frank Frazetta, was distributed by 20th Century Fox, which also distributed Bakshi's 1977 release, "Wizards".

 The animated feature, based on characters Bakshi and Frazetta co-created, was made using the process of rotoscoping, in which scenes were shot in live action
and then traced onto animation cels.
</item 9>

<item 10>
Langto
The term 'Langto' is a colloquial Bengali word meaning Naked and bare.

 The idea behind titling of the Film lies in the very moral of the Story Concept.

 In this three dimensional space of Time, every living being must experience duality.

 We, the Humans, possess an angel and a beast within us.

 Both of them have their own rules and desires to follow.
</item 10>

<item 11>
The Straight Story
The Straight Story is a 1999 internationally co-produced biographical road drama film directed by David Lynch.

 The film was edited and produced by Mary Sweeney, Lynch's longtime partner and co-worker.

 She co-wrote the script with John E. Roach.

 The film is based on the true story of Alvin Straight's 1994 journey across Iowa and Wisconsin on a lawn mower.

 Alvin (Richard Farnsworth) is an elderly World War II veteran who lives with his daughter Rose (Sissy Spacek), a kind woman with an intellectual disability.

 When he hears that his estranged brother Lyle (Harry Dean Stanton) has suffered a stroke, Alvin makes up his mind to go visit him and hopefully make amends
before he dies.

 Because Alvin's legs and eyes are too impaired for him to receive a driving license, he hitches a trailer to his recently purchased thirty-year-old John Deere
110 Lawn Tractor, having a maximum speed of about 5 miles per hour, and sets off on the 240 mile journey from Laurens, Iowa to Mount Zion, Wisconsin.
</item 11>

<item 12>
Wreck-It Ralph
Wreck-It Ralph is a 2012 American 3D computer-animated fantasy-comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 52nd Disney animated feature film.

 The film was directed by Rich Moore, who has directed episodes of "The Simpsons" and "Futurama", and the screenplay was written by Phil Johnston and Jennifer
Lee from a story by Moore, Johnston, and Jim Reardon.

 John Lasseter served as the executive producer.

 The film features the voices of John C. Reilly, Sarah Silverman, Jack McBrayer, and Jane Lynch.

 The film tells the story of the eponymous arcade game villain who rebels against his role and dreams of becoming a hero.

 He travels between games in the arcade and ultimately must eliminate a dire threat that could affect the entire arcade and one that Ralph himself
unintentionally started.
</item 12>

<item 13>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 13>

<item 14>
Return to Snowy River
Return to Snowy River is the original motion picture soundtrack from the 1988 film "The Man from Snowy River II".

 The soundtrack album is named after the American title for the film.
</item 14>

<item 15>
Frenemies (film)
Frenemies is a 2012 teen comedy-drama television film and anthology based on the novel of the same name by Alexa Young which premiered on Disney Channel.

 It features an ensemble cast starring Bella Thorne, Zendaya, Stefanie Scott, Nick Robinson, Mary Mouser and features Connor Price, Jascha Washington and Dylan
Everett.

 The film follows three pairs of teenage friends that go from friends to enemies and back again.

 The film was directed by Daisy Mayer and written by Dava Savel, Wendy Weiner, and Jim Krieg.

 The Disney Channel Original Movie premiered on January 13, 2012 in the United States and Canada.
</item 15>

<item 16>
The Future of Oil: A Straight Story of the Canadian Oil Sands
The Future of Oil: A Straight Story of the Canadian Oil Sands
</item 16>

<item 17>
The Man from Snowy River (1982 film)
The Man from Snowy River is a 1982 Australian drama film based on the Banjo Paterson poem "The Man from Snowy River".

 The film had a cast including Kirk Douglas in a dual role as the brothers Harrison (a character who appeared frequently in Paterson's poems) and Spur, Jack
Thompson as Clancy, Tom Burlinson as Jim Craig, Sigrid Thornton as Harrison's daughter Jessica, Terence Donovan as Jim's father Henry Craig, and Chris Haywood
as Curly.
</item 17>

<item 18>
Woman's film
The woman's film is a film genre which includes women-centered narratives, female protagonists and is designed to appeal to a female audience.

 Woman's films usually portray "women's concerns" such as problems revolving around domestic life, the family, motherhood, self-sacrifice, and romance.

 These films were produced from the silent era through the 1950s and early 1960s, but were most popular in the 1930s and 1940s, reaching their zenith during
World War II.

 Although Hollywood continued to make films characterized by some of the elements of the traditional woman's film in the second half of the 20th century, the
term itself disappeared in the 1960s.

 The work of directors George Cukor, Douglas Sirk, Max Ophüls, and Josef von Sternberg has been associated with the woman's film genre.

 Joan Crawford, Bette Davis, and Barbara Stanwyck were some of the genre's most prolific stars.
</item 18>

<item 19>
Frozen (2013 film)
Frozen is a 2013 American 3D computer-animated musical fantasy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 53rd Disney animated feature film.

 Inspired by Hans Christian Andersen's fairy tale "The Snow Queen", the film tells the story of a fearless princess who sets off on a journey alongside a rugged
iceman, his loyal pet reindeer, and a naïve snowman to find her estranged sister, whose icy powers have inadvertently trapped the kingdom in eternal winter.
</item 19>

<item 20>
Toy Story
Toy Story is a 1995 American computer-animated buddy comedy adventure film produced by Pixar Animation Studios for Walt Disney Pictures.

 The directorial debut of John Lasseter, "Toy Story" was the first feature-length computer-animated film and the first feature film produced by Pixar.

 Taking place in a world where anthropomorphic toys pretend to be lifeless whenever humans are present, the film's plot focuses on the relationship between
Woody, an old-fashioned pullstring cowboy doll (voiced by Tom Hanks), and Buzz Lightyear, an astronaut action figure (voiced by Tim Allen), as they evolve from
rivals competing for the affections of Andy, their owner, to friends who work together to be reunited with Andy as his family prepares to move to a new home.

 The screenplay was written by Joss Whedon, Andrew Stanton, Joel Cohen and Alec Sokolow, based on a story by Lasseter, Pete Docter, Stanton and Joe Ranft.

 The film features music by Randy Newman, and was executive-produced by Steve Jobs and Edwin Catmull.
</item 20>
=== END ITEM id=d219d2ed42f13d26 ===

=== ITEM id=18405412905293de ===
Gold sentences and facts:
Sentence 0: Spike , occasionally referred to as Butch or Killer , is a stern but occasionally dumb American bulldog who is particularly disapproving of cats , but a softie when it comes to mice ( though in his debut appearance , Dog Trouble , Spike goes after both Tom and Jerry ) , and later , his son Tyke . In the shorts Jerry would often try to get Tom in trouble with Spike making him a shoo - in for a beating from the bulldog . Spike has a few weaknesses that Tom tries to capitalize upon : his possessiveness about his bone and his ticklishness . He made his first appearance in the 1942 Tom and Jerry cartoon Dog Trouble , and his first speaking role was in 1944 's The Bodyguard , where he was voiced by Billy Bletcher up until 1949 , from which point he was voiced by Daws Butler . Unlike his father Spike , Tyke does not speak . He only communicates by yapping , whimpering , growling , facial expressions and wagging his tail . In Tom and Jerry Kids , Tyke does have a speaking role in the program and is the first time that viewers were able to hear Tyke speak . Spike is very protective towards his son and gets very angry at Tom if Tyke is bothered or harmed . Although Tyke has spoken in Tom and Jerry Kids , he has laughed in one Tom and Jerry short . After Daws Butler , Maurice LaMarche , Frank Welker , John DiMaggio , Michael Donovan , Phil LaMarr and currently Rick Zieff would all perform Spike 's voice . Tyke 's vocal effects are provided by Frank Welker and speaking roles by Patric Zimmerman .
  Fact 0.0: Spike is occasionally referred to as Butch or Killer.
  Fact 0.1: Spike is a stern but occasionally dumb American bulldog.
  Fact 0.2: Spike is particularly disapproving of cats.
  Fact 0.3: Spike is a softie when it comes to mice.
  Fact 0.4: In his debut appearance, Dog Trouble, Spike goes after both Tom and Jerry.
  Fact 0.5: Spike later appears with his son, Tyke.
  Fact 0.6: In the shorts, Jerry would often try to get Tom in trouble with Spike.
  Fact 0.7: Jerry's trouble-making makes Tom a shoo-in for a beating from the bulldog Spike.
  Fact 0.8: Spike has a few weaknesses.
  Fact 0.9: Tom tries to capitalize on Spike's weaknesses.
  Fact 0.10: Spike's weaknesses include his possessiveness about his bone.
  Fact 0.11: Spike's weaknesses include his ticklishness.
  Fact 0.12: Spike made his first appearance in the 1942 Tom and Jerry cartoon Dog Trouble.
  Fact 0.13: Spike's first speaking role was in 1944's The Bodyguard.
  Fact 0.14: Billy Bletcher voiced Spike up until 1949.
  Fact 0.15: From 1949 onward, Spike was voiced by Daws Butler.
  Fact 0.16: Tyke does not speak, unlike his father Spike.
  Fact 0.17: Tyke only communicates by yapping.
  Fact 0.18: Tyke communicates by whimpering.
  Fact 0.19: Tyke communicates by growling.
  Fact 0.20: Tyke communicates by facial expressions.
  Fact 0.21: Tyke communicates by wagging his tail.
  Fact 0.22: Tyke has a speaking role in Tom and Jerry Kids.
  Fact 0.23: Tom and Jerry Kids was the first time viewers were able to hear Tyke speak.
  Fact 0.24: Spike is very protective towards his son Tyke.
  Fact 0.25: Spike gets very angry at Tom if Tyke is bothered or harmed.
  Fact 0.26: Tyke has spoken in Tom and Jerry Kids.
  Fact 0.27: Tyke has laughed in one Tom and Jerry short.
  Fact 0.28: After Daws Butler, Maurice LaMarche performed Spike's voice.
  Fact 0.29: After Daws Butler, Frank Welker performed Spike's voice.
  Fact 0.30: After Daws Butler, John DiMaggio performed Spike's voice.
  Fact 0.31: After Daws Butler, Michael Donovan performed Spike's voice.
  Fact 0.32: After Daws Butler, Phil LaMarr performed Spike's voice.
  Fact 0.33: Rick Zieff currently performs Spike's voice.
  Fact 0.34: Frank Welker provides Tyke's vocal effects.
  Fact 0.35: Patric Zimmerman provides Tyke's speaking roles.

Retrieved items:
<item 1>
List of Tom and Jerry characters
`` Tom '' is a generic name for a male cat . He is usually but not always , portrayed as living a comfortable , or even pampered life , while Jerry ( named ``
Jinx '' in his debut appearance ) is a small , brown , house mouse who always lives in close proximity to Tom . Despite being very energetic , determined and
much larger , Tom is no match for Jerry 's wits . Jerry also possesses surprising strength for his size , approximately the equivalent of Tom 's , lifting items
such as anvils with relative ease and withstanding considerable impacts . Although cats typically chase mice to consume them , it is quite rare for Tom to
actually try to consume Jerry . Most of his attempts are just to torment or humiliate Jerry , sometimes in revenge , and sometimes to obtain a reward from a
human for catching Jerry . By the final `` fade - out '' of each cartoon , Jerry usually emerges triumphant , while Tom is shown as the loser . However , other
results may be reached . On rare occasions , Tom triumphs , usually when Jerry becomes the aggressor or when he pushes Tom a little too far .
</item 1>

<item 2>
List of Tom and Jerry characters
27 Uncle Pecos 2.28 Radio 2.29 Jackass 3 Gene Deitch era 3.1 Clint Clobber 3.2 Mad Scientist 3.3 Thin Lady 4 Chuck Jones era 4.1 Tiny Bulldog 4.2 Porpoise 5 The
Tom and Jerry Show 5.1 Broke 5.2 Robin Ho Ho and his merry men 5.3 Sheriff of Nottingham 5.4 Yvonne Jockalong 5.5 Sergeant Farce 5.6 Alley Cat Gang 6 The Tom
and Jerry Comedy Show 6.1 Droopy 6.2 Barney Bear 6.3 McWolf 7 Tom & Jerry Kids 7.1 Dripple 7.2 Miss Vavoom 7.3 Calaboose Cal 7.4 Urfo 7.5 Clyde 7.6 Kyle the Cat
7.7 Bernie the Swallow 7.8 Wild Mouse 7.9 Moncy 7.10 Sheriff Potgut 7.11 Gator Brothers 7.12 Stinky Jr .
</item 2>

<item 3>
List of Tom and Jerry characters
References ( edit ) Jump up ^ Deitch , Gene ( 2015 ) . Tom and Jerry ... and Gene in Tom and Jerry : The Gene Deitch Collection ( DVD ) . 20th Century Fox . Tom
and Jerry Characters Tom Cat Jerry Mouse Butch Nibbles Spike and Tyke Mammy Two Shoes Theatrical releases Tom and Jerry ( shorts ) Spike and Tyke ( shorts ) The
Movie Cameos Anchors Aweigh Dangerous When Wet DVD releases of shorts Spotlight Collection Golden Collection Chuck Jones Collection Classic Collection Deluxe
Anniversary Collection Gene Deitch Collection Television series Show ( 1975 ) Comedy Show Kids Show episodes Tales Show ( 2014 ) episodes Television specials
Hanna - Barbera 's 50th : A Yabba Dabba Doo Celebration The Mansion Cat Santa 's Little Helpers Direct - to - video films The Magic Ring Blast Off to Mars The
Fast and the Furry Shiver Me Whiskers A Nutcracker Tale Meet Sherlock Holmes The Wizard of Oz Robin Hood and His Merry Mouse Giant Adventure The Lost Dragon Spy
Quest Back to Oz Willy Wonka and the Chocolate Factory Other formats Video games Soundtrack Related William Hanna Joseph Barbera Scott Bradley Hanna - Barbera
Founders William Hanna
</item 3>

<item 4>
List of Tom and Jerry characters
Purportedly inspired by legendary Southern California car dealer Cal Worthington . He is voiced by Phil Hartman . Urfo ( edit ) Urfo is a six - legged alien dog
that arrives on Earth many times and helps Jerry fend off Tom . His owners often send people to retrieve him . Clyde ( edit ) A fat cat that often one puts in
problems , and when Tom and Jerry save him , he promises to be their better friend ( Although for Tom and Jerry he is like a punishment ) . Voiced by Brian
Cummings . Kyle the cat ( edit ) A mangy orange cat that first appeared as the antagonist of Spike and / or Tyke . Voiced by Pat Fraley . Bernie the Swallow (
edit ) A medically challenged yellow swallow that is friends with Jerry in `` Hard to Swallow '' . He had a color change to blue in `` Swallow the Swallow ''
and `` Grab that Bird '' as he is chased mostly by Clyde and Kyle . Voiced by David L. Lander .
</item 4>

<item 5>
List of Tom and Jerry characters
Like many other early human characters , her face was never shown . Chuck Jones era ( edit ) The following characters were introduced in the theatrical shorts
that were produced by Chuck Jones in the 1960s . Tiny bulldog ( edit ) This nameless mouse - sized bulldog , designed similarly to Spike the Bulldog , is Jerry
's pet dog companion in only two shorts : The Cat 's Me - Ouch and Purr - Chance to Dream . His role is similar to Spike in cartoons such as The Bodyguard , Fit
To Be Tied , and Much Ado About Mousing , which is to defend Jerry against Tom . He is presumably the oldest son of Spike before Tyke , and this could be
identified by his looks and personality that is similar to his father Spike . Unlike Spike and Tyke he has a big bite ( similar to those of Looney Tunes '
Tasmanian Devil ) . Porpoise ( edit ) A shark who tries to eat Tom and Jerry . He appears in Cannery Rodent , Puss ' n ' Boats , Filet Meow and Surf - Bored Cat
.
</item 5>

<item 6>
List of Tom and Jerry characters
The most frequent love interest of Tom 's is Toodles Galore , who never has any dialogue in the cartoons . Despite five shorts ending with a depiction of Tom 's
apparent death , his demise is never permanent ; he even reads about his own death in a flashback in Jerry 's Diary . He appears to die in explosions in Mouse
Trouble ( after which he is seen in heaven ) , Yankee Doodle Mouse and in Safety Second , while in The Two Mouseketeers he is guillotined offscreen . Hanna -
Barbera era ( edit ) The following characters were introduced in the theatrical shorts that were directed by William Hanna and Joseph Barbera . Spike and Tyke (
edit ) Main article : Spike and Tyke ( characters ) Spike , occasionally referred to as Butch or Killer , is a stern but occasionally dumb American bulldog who
is particularly disapproving of cats , but a softie when it comes to mice ( though in his debut appearance , Dog Trouble , Spike goes after both Tom and Jerry )
, and later , his son Tyke .
</item 6>

<item 7>
List of Tom and Jerry characters
In the Mouseketeer shorts , Nibbles speaks in French and English . He also is not Jerry 's nephew ; rather , he is the son of François Mouse -- who does not
make an appearance , but his name was given in two letters in the short Touché , Pussy Cat ! Nibbles is often mistaken for a girl due to the extaordinarily high
pitched voice . He was voiced by Tara Strong in Tom and Jerry : The Magic Ring , Kath Soucie from 2010 , onwards , and Nancy Cartwright in War of the Whiskers .
Quacker ( edit ) Quacker at the end of That 's My Mommy Another recurring character in the series was Little Quacker the duckling , who was later adapted into
the Hanna - Barbera character Yakky Doodle . He appears in Little Quacker , The Duck Doctor , Just Ducky , Downhearted Duckling , Southbound Duckling , That 's
My Mommy , Happy Go Ducky , and The Vanishing Duck . Quacker talks a lot compared to Tom and Jerry . His voice is a ' duck voice ' similar to Disney 's Donald
Duck .
</item 7>

<item 8>
List of Tom and Jerry characters
He is always with his father and they always do the same ( although sometimes Dripple thinks `` better '' than his father ) . The identity of his mother is
never mentioned or even addressed , although , due to Droopy 's frequent relationships with Miss Vavoom , it can be assumed that his mother is either dead or is
divorced from Droopy with no visitation rights prior to the events of the series . He is voiced by Charlie Adler . Miss Vavoom ( edit ) The contiguous woman of
the show . She is very seductive and she always takes different hairdos . She always is conquered by Droopy and most of times is the greater target of McWolf .
Sometimes she is called Bubbles Vavoom , Ultra Vavoom , Sugar Vavoom , etc . Her character is based on Red from Red Hot Riding Hood . She is voiced by Teresa
Ganzel . Calaboose Cal ( edit ) A gold cat owner of a show of demonstration and participation . He is arrogant ( sometimes ) , has a rancher accent , and is
sometimes presented as an enemy to Tom .
</item 8>

<item 9>
List of Tom and Jerry characters
In his first appearance , however , Butch was an antagonist , tormenting Tom after Tom 's young girl owner treated him like a baby -- to the point of dressing
Tom up in a diaper , a bonnet , and pink paw mittens . Thus costumed , Tom could n't help but be a figure of fun -- both for Butch and his gang , and for Jerry
. Butch also battles with Tom over Toodles Galore and her affections in a couple of shorts including the 1946 short , Springtime for Thomas and the 1951 short
Casanova Cat . In some cartoons , such as A Mouse in the House , Butch battles with Tom to catch Jerry . He is voiced by Maurice LaMarche in Tom and Jerry : The
Magic Ring , Tony Cervone in The Karate Guard , Colin Murdock in Tom and Jerry Tales , Billy West in Tom and Jerry in War of the Whiskers , and Joey D'Auria in
The Tom and Jerry Show .
</item 9>

<item 10>
List of Tom and Jerry characters
He is based on the character from Robin Hood tales . Yvonne jockalong ( edit ) Love interest to both Tom and Jerry , she appears in Sky Bunny and The Tennis
Menace . Sergeant farce ( edit ) A police officer who appears in See Dr. Jackal and Hide and in The Police Kitten where he is the superior officer to both Tom
and Jerry . Alley Cat Gang ( edit ) The Tom and Jerry Comedy Show ( edit ) The following characters were introduced in the television series The Tom and Jerry
Comedy Show . Droopy ( edit ) Main article : Droopy Dog A Basset Hound often with a miserable look on his face , originally introduced in the Tex Avery shorts
of the 1940s . He first made a poster cameo in Matinee Mouse . He also appeared in the Droopy and Dripple segments of Tom and Jerry Kids . He is sometimes an
adversary of Spike . He would also appear in Tom and Jerry Tales and would appear in the direct - to - video films .
</item 10>

<item 11>
List of Tom and Jerry characters
In Tom and Jerry : Spy Quest , they are seen working for Doctor Zin . They also make an appearance in Tom and Jerry : Willy Wonka and the Chocolate Factory .
They were named after the Warner Bros. 1943 short Tin Pan Alley Cats . Tin is voiced by Greg Ellis , Pan by Jess Harnell and Alley by Richard McGonagle . Butch
( dog ) ( edit ) Main article : Butch Dog ( Tex Avery ) Butch ( Originally known as Spike , until renamed as Butch to avoid confusion with Spike from the Tom
and Jerry cartoons ) is the name of another bulldog from Tex Avery 's shorts in the 1940s and 1950s . He was one of the main antagonists in Droopy shorts (
although he was replaced by Hanna - Barbera 's Spike in the 1980s ) and also had a series of his own . He appears in a number of movies e.g. Tom and Jerry and
the Wizard of Oz and Tom and Jerry : The Magic Ring . References ( edit ) Jump up ^ Deitch , Gene ( 2015 ) .
</item 11>

<item 12>
List of Tom and Jerry characters
This backfired and left Mechano with a black face , while crying in frustration . He sneaks back and promptly shoots Tom , who attempts to shoot Mechano back
for his insubordination . However , the shot came out on the wrong end and Tom faints leaving Mechano laughing himself silly . He also appeared in the Tom and
Jerry Tales episode `` Tin Cat of Tomorrow '' where he is named Verminator 7000 . Mechano ( called `` Robot Cat '' ) also appeared as a fighter in the video
game , War of the Whiskers , and was voiced by Dee Bradley Baker . The St. Bernard ( edit ) The St. Bernard is a dog who first appeared in Puttin ' on the Dog
and then again in The A-Tom - Inable Snowman . Unlike other dogs in the series , he is not hostile to cats and even attends Tom medically . Eagle ( edit ) Eagle
is an Eagle that tries to steal Jerry for food from Tom .
</item 12>

<item 13>
List of Tom and Jerry characters
Occasionally , they bond over a mutual sentiment towards an unpleasant experience and their attacking each other is more play than serious attacks . Multiple
shorts show the two getting along with minimal difficulty , and they are more than capable of working together when the situation calls for it , usually against
a third party who manages to torture and humiliate them both . Sometimes this partnership is forgotten quickly when an unexpected event happens , or when one
character feels that the other is no longer necessary . This is the case in Posse Cat , when they agree that Jerry will allow himself to be caught if Tom agrees
to share his reward dinner , but Tom then reneges . Other times however , Tom does keep his promise to Jerry and the partnerships are not quickly dissolved
after the problem is solved . Tom changes his love interest many times . The first love interest is Toots who appears in Puss n ' Toots , and calls him `` Tommy
'' in The Mouse Comes to Dinner . He is also interested in a cat called Toots in The Zoot Cat although she has a different appearance to the original Toots .
</item 13>

<item 14>
List of Tom and Jerry characters
11 Gator Brothers 7.12 Stinky Jr . McWolf 7.13 Screwball Squirrel 7.14 Lightning Bolt the Super Squirrel 8 Tom and Jerry Tales 8.1 Morizzio 8.2 Princess 9 The
Tom and Jerry Show 9.1 Rick and Ginger 9.2 Napoleon 9.3 Hamster 9.4 Newt 9.5 Bot 9.6 Beatie and Hildie 9.7 The Detective 9.8 Dr. Bigby 9.9 Skid 10 Tom and Jerry
movies 10.1 Biff Buzzard and Buzz Blister 10.2 Tin , Pan and Alley 10.3 Butch ( dog ) 11 References Main characters ( edit ) Tom cat and Jerry Mouse ( edit )
Main articles : Tom Cat and Jerry Mouse Tom ( named `` Jasper '' in his debut appearance ) is a grey and white domestic shorthair cat . `` Tom '' is a generic
name for a male cat .
</item 14>

<item 15>
List of Tom and Jerry characters
Butch is usually decipted as a homeless alley / street cat although in the 1956 short , Blue Cat Blues , Butch is apparently a millionaire who wins the
attention of Tom 's love interest due to his immense wealth much to Tom 's dismay . Butch also appears in the Spike and Tyke cartoon Scat Cats as a house cat
owned by George and Joan who in the original series own Tom . Toodles Galore ( edit ) Toodles Galore is an attractive white female cat , and is supposedly Tom
's usual love interest , although Tom is a reputed playboy , and had other love interests before and after Toodles . Toodles is the only love interest who
appeared more than twice , and is probably the most favored . During the classic era , Tom had to compete twice against Butch and even once against Spike for
Toodles 's affection , and he lost them all . In Casanova Cat , Toodles fell in love with Jerry . However , in her final short Love Me , Love My Mouse , she
remained with Tom .
</item 15>

<item 16>
List of Tom and Jerry characters
Later Tom and Jerry shorts are set in what appears to be Mammy 's own house . Her face is never seen ( with the exception of 1950s Saturday Evening Puss , in
which her face is very briefly seen as she runs towards the camera ) , and she usually wallops the cat ( whom she usually addresses as `` Thomas '' ) with a
broom when he misbehaves . When Mammy was not present , other humans would sometimes be seen , usually from the neck down as well . Mammy would appear in many
cartoons until 1952 's Push - Button Kitty ; Mammy 's character was retired after that year following McDaniel 's death . Later cartoons would instead show Tom
and Jerry living with a 1950s suburban couple . Soon after , virtually all humans in the series had visible faces . Nibbles ( edit ) Main article : Nibbles (
Tom and Jerry ) Nibbles in the 1949 theatrical short The Little Orphan Nibbles ( also known as Tuffy ) is the little , blue / gray , diaper - wearing orphan
mouse who is close to Jerry and appears frequently with him , especially in the comics .
</item 16>

<item 17>
List of Tom and Jerry characters
Trojan Dog ' in Tom and Jerry Comedy Show ) and movies thereafter . In his first appearance , the mad scientist is the owner of Jerry ( who is also his
assistant ) and has numerous cats trapped in a prison . When Jerry picks an orange cat named Lightning , the other cats flee in terror as the scientist pulls
him out for his latest experiment . He switches the mind of the orange cat with that of a bulldog and presents him as his present to Jerry . Thin lady ( edit )
An unnamed thin white lady became Tom 's owner in Buddies Thicker Than Water . Gene Deitch opted not to use Mammy 's character in his shorts , as he felt a ``
stereotypical black housekeep '' character `` did n't work in a modern context . '' Chuck Jones would also use her in The Unshrinkable Jerry Mouse and in the
re-animated version of Saturday Evening Puss . She also appeared in the movie Tom and Jerry : The Fast and the Furry . Like many other early human characters ,
her face was never shown .
</item 17>

<item 18>
List of Tom and Jerry characters
( as a ticking time bomb set by Tom ) . Toots ( edit ) Toots is the name given to three different characters that have appeared infrequently . The first of
these is a fluffy beige cat who appears in Puss n ' Toots and The Mouse Comes to Dinner , the latter being her only speaking role . She also has a cameo in
Smitten Kitten . This version of Toots also appeared in some 1940s Tom and Jerry comics . Toots is also a different cat by the same name who appears in The Zoot
Cat and in the Tom and Jerry Tales episode `` Kitty Cat Blues . '' She has occasionally and erroneously been referred to as `` Sheikie , '' but this is actually
Tom 's nickname , as seen on a gift card in the cartoon . Finally Toots is the name of a mouse who serves as Jerry 's love interest in Blue Cat Blues . King of
France ( edit ) In some of the mouseketeer series of cartoons , Tom serves the king of France . This is an obvious reference to Louis XVI of France , who is
shown as an extremely short - tempered and cruel monarch .
</item 18>

<item 19>
List of Tom and Jerry characters
His bigger role was in Timid Tabby where he finally overcomes his fear . He also appeared in Tom and Jerry Kids where his fear seems to have re-instated even
though he pretended it has not ( his name was changed to Tim in that short ) . Fluff , Muff and Puff ( edit ) Fluff , Muff and Puff are a trio of brown , black
and orange kittens that first appeared in Heavenly Puss as adorable kittens - who were murdered by drowning - in a cameo role ( that happened in Tom 's dream )
. They also appeared in Triplet Trouble as cute but extremely mischievous kittens . They also appeared in The Tom and Jerry Show . Chérie ( edit ) Chérie is a
brown / grey female mouse who serves as Jerry 's love interest . She first appeared at the end of Springtime for Thomas , and then later in Smitten Kitten ,
Touché , Pussy Cat ! ( only cartoon where she has an identical twin ) , Tom and Chérie ( the first cartoon where she is named ) and The Mouse from H.U.N.G.E.R.
( as a ticking time bomb set by Tom ) .
</item 19>

<item 20>
List of Tom and Jerry characters
After over nearly six decades of absence , Meathead re-appeared in The Tom and Jerry Show episode Cruisin ' for a Bruisin ' as a lead antagonist , while a drag
version of the character named Meathelda appeared in the episode Hop to It ! George and Joan ( edit ) George and Joan are an average middle class white couple ,
who debuted in the 1954 short Pet Peeve . They are the new owners of Tom and Spike , but Tom likes to keep Joan company and Spike likes to keep George company .
Joan is often seen either cooking or sitting on her armchair knitting or sewing a dress with Tom keeping her company . George , on the other hand , hates the
monthly bills and complains that they 're too expensive . But when he 's not complaining about the bills , he is sitting in his armchair or on the sofa reading
the newspaper wearing his smart purple or grey suit and Spike is keeping him company . Both George and Joan are very kind and polite towards each other and Tom
and Spike .
</item 20>
=== END ITEM id=18405412905293de ===
