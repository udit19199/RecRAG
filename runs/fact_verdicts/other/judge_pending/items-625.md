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

=== ITEM id=4d1440c54518666b ===
Gold sentences and facts:
Sentence 0: Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
  Fact 0.0: Hänt Extra is a Swedish language magazine.
  Fact 0.1: Hänt Extra is a weekly magazine.
  Fact 0.2: Hänt Extra is a celebrity and youth magazine.
  Fact 0.3: Hänt Extra is published by Aller Media.
  Fact 0.4: Hänt Extra is published in Stockholm, Sweden.
Sentence 1: Tea Moderna (Macedonian: Теа Модерна ) is a Macedonian woman's weekly magazine women.
  Fact 1.0: Tea Moderna is a Macedonian woman's weekly magazine.
  Fact 1.1: Tea Moderna's name in Macedonian is Теа Модерна.
  Fact 1.2: Tea Moderna is a magazine for women.

Retrieved items:
<item 1>
Micom Film and TV Productions
MICOM Film and TV Productions was established in 1989 by Sreco Mihelcic in a Former Yugoslavian republic Slovenia.

 In the early 90' company joined two sons, Matjaz Mihelcic - Program director, Producer and Vasja Mihelcic - technical director and Executive Producer.

 MICOM was in 1990s the leading Slovenian creative house, producing TV shows for youth, popular entertainment TV shows and discovered many new TV concepts.

 Micom discovered many talents, different creative people and gave them possibility to express themselves.

 The most popular TV shows were: Lahkih nog naokrog (educational youth TV series), Cari zacimb (entertaining cooking TV series), Razpoke v casu (fantasy TV
series).

 They also produced documentary movies.

 One of them got in 1996 internationally release - Fight for the river and it's distributed by International Historic Films.

.

 In the beginning of 2000 company joined Marjana Mihelcic.

 It was a family based company with long tradition in show and entertainment business.
</item 1>

<item 2>
Profiles span journalists, artists, politicians, scholars and public figures: Nikola Mladenov founded Macedonia’s respected Fokus and inspired an
investigative-journalism award; Johannes Grenzfurthner leads art group monochrom; François Genoud financed Nazi networks and Middle Eastern militants; Edmund de
Unger collected Islamic art; Adel Ferdosipour hosts Iran’s Navad; Hans Aschenborn painted African wildlife; Katarina Ivanovska models and acts. Nicolae
Titulescu
</item 2>

<item 3>
Albanian Coalition &quot;Perspective&quot;
The Albanian Coalition "Perspective" is an Albanian political party in Montenegro.
</item 3>

<item 4>
Football Weekly
Football Weekly is a podcast about football, hosted by "The Guardian" newspaper in the United Kingdom.

 Originally provided weekly (as its name suggests), its popularity led to a mid-weekly spinoff, "Football Weekly Extra".

 "Football Weekly" airs on Mondays during the European football season, after the weekend's fixtures, while "Football Weekly Extra" airs on Thursdays.

 During the Euro 2008, World Cup 2010, Euro 2012, World Cup 2014 and Euro 2016 tournaments the podcast aired daily.
</item 4>

<item 5>
The entries profile publishers, periodicals, and literary figures: Random House imprints Villard and Simon & Schuster; Macedonian weekly *Makedonsko Sonce*;
Nepalese regent and pioneering author Queen Tripurasundari; print-on-demand firm Mimeo; stamp reference Minkus; radical Black British publisher
Bogle-L’Ouverture; spiritual media company Sounds True; historical reprint specialist Applewood; podsafe music network PMN; speculative-fiction zine *LC
</item 5>

<item 6>
Den Za Nas
Den Za Nas (in Macedonian: Ден за нас ) is the title of the fourth Macedonian language album by the Macedonian superstar Toše Proeski released in 2004.

 It is a 2-CD set which contains all of the songs performed on the National final in order to select a song for the Eurovision Song Contest 2004 with which
Proeski would represent Macedonia in the contest.

 The winning song was "Life" which qualified for the final and finished on the 14th place in the final.

 Some extra songs such as "Dzvezdo Severnice", "Me Sakaš So Zborovi", "Ima Li Den Za Nas" and others were recorded especially for the album.
</item 6>

<item 7>
The entries cover magazines, journalists, writers, and the meaning of “review.” Children’s titles include bimonthly Jack and Jill and National Wildlife
Federation nature magazines Ranger Rick, Ranger Rick Jr., and Ranger Rick Cub. Women’s magazines include Macedonian Tea Moderna and Danish ALT for Damerne.
Other publications range from Adventist Review and conservative National Review to the Human Life Review, Henry James Review, and defunct American Mercury and
Insurgent49. Profiles include Rosie O’Donnell
</item 7>

<item 8>
Albania is a parliamentary republic in the Balkans, bordering Montenegro, Kosovo, North Macedonia and Greece, with Adriatic and Ionian coastlines; Tirana is its
capital. Albanians, including Gheg speakers, live across the region, notably in Kosovo, North Macedonia and Montenegro. Montenegro recognizes several minority
languages and supports minority-language media and education. Serbia gained Kosovo and Vardar Macedonia in the Balkan Wars. The text also briefly describes
Turks, Azerbaijanis
</item 8>

<item 9>
Alt for Damerne
ALT for Damerne (meaning "All for the Ladies" in English) is a Danish language weekly women's magazine published in Copenhagen, Denmark.
</item 9>

<item 10>
Makedonsko Sonce
Makedonsko Sonce (Macedonian: ; English: Macedonian Sun ) is a weekly magazine published in the Republic of Macedonia.

 The title means "Macedonian Sun", referring to the Vergina Sun, which is used in the logo of the magazine.

 It was established by Gjorgija (George) Atanasoski and the first edition was published on June 24, 1994.

 It describes its own political stance as affirming "Macedonian national values, not only on territory of Macedonia but also in the other parts of ethnic
Macedonia".
</item 10>

<item 11>
Darza
Darza (Albanian: "Darzë" , Montenegrin and ) is a village in the Ulcinj Municipality, southeastern Montenegro.

 It is a multi-ethnic settlement, inhabited by Montenegrins, Serbs and Albanians.

 According to the 2003 census, the total population was 119.
</item 11>

<item 12>
Football Weekly is The Guardian’s football podcast: Mondays, with Thursday spin-off Football Weekly Extra; it aired daily during major tournaments from Euro
2008 to Euro 2016. Football World, founded in 1921, became Athletic World and then Outing in 1924. World Soccer, established in 1960, covers international
football and belongs to the European Sports Magazines group. TENNIS publishes eight issues yearly. Argentina’s El Gráfico, founded in 1919, is
</item 12>

<item 13>
Hänt Bild
Hänt Bild is a celebrity magazine published in Sweden.

 The magazine was started in 2003.

 It is part of Aller Media AB.

 It is published on a weekly basis.
</item 13>

<item 14>
Hänt Extra
Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
</item 14>

<item 15>
Hänt Bild (Swedish weekly, 2003–, Aller); Hänt Extra (Swedish celebrity/youth weekly); Girlfriends (lesbian culture, 1993–2006); Rap-Up (hip-hop/R&B quarterly,
2001–); Sculptural Pursuit (quarterly art); DIVA (UK lesbian monthly, 1994–); Elle (global fashion/lifestyle, founded 1945); Girls’ Life (US teen, 1994–
</item 15>

<item 16>
2015 Macedonian Football Supercup
The 2015 Macedonian Supercup was the 3rd Macedonian Football Supercup, an annual Macedonian football match played between the winners of the previous season's
First League and Macedonian Cup.

 The game will be played between Rabotnički, who beat Teteks to win the 2015 Macedonian Cup Final, and Vardar, champions of the 2014–15 First League.

 It was played at Philip II Arena, Skopje and was won by Vardar by 4–3 on penalties after the match was ended 1–1 after the regular and extra time.
</item 16>

<item 17>
Nikola Mladenov
Nikola Mladenov (Macedonian: Никола Младенов ; 10 March 1964 – 26 March 2013) was a Macedonian journalist, actor, founder and managing editor of the weekly
newspaper "Fokus", widely regarded as one of the most reputable journalists in Macedonia, who along with his colleagues from the newspaper "Mlad borec" is
considered to have laid the basis for the pluralistic principles in the Macedonian journalism.

 The "Award for best research story of the year – Nikola Mladenov", which is awarded by the Macedonian Institute for Media, is named after him.
</item 17>

<item 18>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 18>

<item 19>
Katarina Ivanovska
Katarina Ivanovska (Macedonian: Катарина Ивановска ; born 18 August 1988) is a Macedonian model and actress.

 She began her modeling career in 2004, appearing at Milan Fashion Week after winning the Look Models International model search in Macedonia.

 In December, 2004, she appeared in a pictorial for "Elle" magazine and has also appeared in "Citizen K", "Stiletto" and the Italian and Russian "Vogue".

 She has been featured on the covers of "Diva" and "Maxima" magazines and in advertisements for D&G in 2006.

 She is considered the most successful Macedonian model.

 In 2010, Ivanovska appeared in Serbian "Elle" magazine.

 In 2011 she signed a contract for advertising Victoria's Secret products.

 In 2011 she got her first acting job in the Macedonian World War II film, "The Third Half", landing the lead role of a young Jewish girl named Rebecca.
</item 19>

<item 20>
Tea Moderna (magazine)
Tea Moderna (Macedonian: Теа Модерна ) is a Macedonian woman's weekly magazine women.
</item 20>
=== END ITEM id=4d1440c54518666b ===

=== ITEM id=8ce4f68e0bab4f9c ===
Gold sentences and facts:
Sentence 0:  The journalist in question is Joe McGinniss; the murderer is the former Special Forces captain Dr. Jeffrey R. MacDonald, who became the subject of McGinniss' 1983 book "Fatal Vision".
  Fact 0.0: The journalist in question is Joe McGinniss.
  Fact 0.1: The murderer is the former Special Forces captain Dr. Jeffrey R. MacDonald.
  Fact 0.2: Dr. Jeffrey R. MacDonald became the subject of Joe McGinniss' 1983 book 'Fatal Vision'.
Sentence 1: Jeffrey Robert MacDonald (born October 12, 1943) is an American medical doctor who was convicted in 1979 of murdering his pregnant wife and two daughters in February 1970.
  Fact 1.0: Jeffrey Robert MacDonald was born on October 12, 1943.
  Fact 1.1: Jeffrey Robert MacDonald is an American medical doctor.
  Fact 1.2: Jeffrey Robert MacDonald was convicted in 1979 of murdering his pregnant wife.
  Fact 1.3: Jeffrey Robert MacDonald was convicted in 1979 of murdering his two daughters.
  Fact 1.4: The murders took place in February 1970.

Retrieved items:
<item 1>
Mazengarb Report
The Mazengarb Report of 1954, formally titled the "Report of the Special Committee on Moral Delinquency in Children and Adolescents", resulted from a
ministerial inquiry (the Special Committee on Moral Delinquency in Children and Adolescents) sparked primarily by two infamous and well-publicised events in New
Zealand's history: the 22 June 1954 Parker–Hulme murder case (subject of the 1994 Peter Jackson film "Heavenly Creatures") and the 20 June 1954 "Petone
incident".

 The report gained its name from the inquiry chairman, Queen's Counsel Ossie Mazengarb.
</item 1>

<item 2>
Fatal Intuition
Fatal Intuition (; lit.

 "It's Him") is a 2015 South Korean crime thriller film written and directed by Yun Jun-hyeong.
</item 2>

<item 3>
Jeffrey R. MacDonald
Jeffrey Robert MacDonald (born October 12, 1943) is an American medical doctor who was convicted in 1979 of murdering his pregnant wife and two daughters in
February 1970.
</item 3>

<item 4>
Going to Extremes (book)
Going to Extremes is a non-fiction book by Joe McGinniss.

 It was first published in 1980.

 The book is about McGinniss' travels through Alaska for a year.

 The book became a best-seller.
</item 4>

<item 5>
Fatal Vision (miniseries)
Fatal Vision is a 1984 American television miniseries based on the account, in the book of the same name, of the murders in 1970 at Fort Bragg of the wife and
daughters of U.S. Army officer Jeffrey R. MacDonald.
</item 5>

<item 6>
Dannel McCollum
Dannel McCollum was the mayor of Champaign, Illinois from 1987-1999.

 He is the author of the book "The Lord Was Not on Trial" about his mother Vashti McCollum's landmark 1948 Supreme Court case McCollum v. Board of Education,
which struck down religious education in public schools.

 He also wrote the book "Remembering Champaign County".
</item 6>

<item 7>
The Journalist and the Murderer
The Journalist and the Murderer is a study by Janet Malcolm about the ethics of journalism, published by Alfred A. Knopf/Random House in 1990.

 It is an examination of the professional choices that shape a work of non-fiction, as well as a rumination on the morality that underpins the journalistic
enterprise.

 The journalist in question is Joe McGinniss; the murderer is the former Special Forces captain Dr. Jeffrey R. MacDonald, who became the subject of McGinniss'
1983 book "Fatal Vision".
</item 7>

<item 8>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 8>

<item 9>
Smiley face murder theory
The Smiley face murder theory (variations include Smiley face murders, Smiley face killings, Smiley face gang, and others) is a theory advanced by two retired
New York City detectives, Kevin Gannon and Anthony Duarte, that a number of young men found dead in bodies of water across several Midwestern American states
over the last decade did not accidentally drown, as concluded by law enforcement agencies, but were victims of a serial killer or killers.

 The term "smiley face" became connected to the alleged murders when it was made public that the police had discovered graffiti depicting a smiley face near
locations where they think the killer dumped the bodies in at least a dozen of the cases.

 The response of law enforcement investigators and other experts to Gannon and Duarte's theory has been largely skeptical.
</item 9>

<item 10>
Fatal Vision controversy
The controversy over Fatal Vision, journalist and author Joe McGinniss's best-selling 1983 true crime book, is a decades-long dispute spanning several court
cases and discussed in several other published works.
</item 10>

<item 11>
Fatal Vision (disambiguation)
Fatal Vision is the 1983 true crime book by Joe McGinniss which lies at the center of the "Fatal Vision" controversy.
</item 11>

<item 12>
Richard Hauptmann
Bruno Richard Hauptmann (November 26, 1899 – April 3, 1936) was a German-born carpenter who was convicted of the abduction and murder of the 20-month-old son of
aviator Charles Lindbergh and his wife Anne Morrow Lindbergh.

 The Lindbergh kidnapping became known as "The Crime of the Century".

 Hauptmann proclaimed his innocence to the end, but he was convicted of first degree murder and executed in 1936 in the electric chair at the New Jersey State
Prison.
</item 12>

<item 13>
Sten Forshufvud
Sten Gabriel Bernhard Forshufvud (9 February 1903 – 25 June 1985) was a Swedish dentist and physician, and amateur toxicologist (expert on poisons) who
formulated and supported the controversial theory that Napoleon was assassinated by a member of his entourage while in exile.

 He wrote a book, in Swedish, about this in 1961, which was translated the following year as "Who Killed Napoleon?"

 He later published his ideas in English, in the 1983 book "Assassination At St. Helena: The Poisoning Of Napoleon Bonaparte," a book on whose authorship Ben
Weider, co-author (with David Hapgood) of the book "The Murder Of Napoleon," published the year earlier, which also advanced Forshufvud's ideas, collaborated.
</item 13>

<item 14>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 14>

<item 15>
Deadfall (1993 film)
Deadfall is a 1993 crime drama film directed by Christopher Coppola.

 Coppola co-wrote the script with Nick Vallelonga.

 The film stars Michael Biehn, Nicolas Cage, Charlie Sheen, James Coburn, and Peter Fonda.

 It is also the prime influence on the song 'Deadfall', written by the American hardcore punk band Snot.

 A prequel/sequel, "Arsenal", starring Nicolas Cage as his character Eddie King, was released in 2017.
</item 15>

<item 16>
Cordelia Botkin
Cordelia Botkin (1854 – March 7, 1910) was an American murderer who sent a box of poisoned candy to her ex-lover's wife.

 This was the first American prosecution for a crime which took place in two different jurisdictions, as Botkin had sent the poison from California, but it was
received in Delaware.
</item 16>

<item 17>
The Entity
The Entity is a 1982 American horror film directed by Sidney J. Furie and written by Frank De Felitta, who adapted his 1978 novel of the same name.

 It stars Barbara Hershey as a woman who is raped and tormented by an invisible assailant.

 Despite being filmed and planned for a release in 1981, the movie was not released in worldwide theaters until September 1982 and February 1983 in the United
States.

 Like the novel, the film is based on the 1974 Doris Bither case.
</item 17>

<item 18>
Fatal Vision (goggles)
Fatal Vision goggles are a line of training tools for simulating the effects of alcohol and drug intoxication without actually using these substances.
</item 18>

<item 19>
Obsession (1976 film)
Obsession is a 1976 psychological thriller/mystery film directed by Brian De Palma, starring Cliff Robertson, Geneviève Bujold, John Lithgow, and Stocker
Fontelieu.

 The screenplay was by Paul Schrader, from a story by De Palma and Schrader.

 Bernard Herrmann provided the film's soundtrack prior to his death in 1975.

 The story is about a New Orleans businessman who is haunted by guilt following the death of his wife and daughter during a kidnapping-rescue attempt.

 Years after the tragedy, he meets and falls in love with a young woman who is the exact look-alike of his long dead wife.
</item 19>

<item 20>
Convicted (1950 film)
Convicted is a 1950 American crime film noir directed by Henry Levin starring Glenn Ford and Broderick Crawford.

 It was the third Columbia Pictures film adaptation of the 1929 stage play "The Criminal Code" by Martin Flavin, following Howard Hawk's "The Criminal Code"
(1931) and John Brahm's "Penitentiary" (1938).
</item 20>
=== END ITEM id=8ce4f68e0bab4f9c ===

=== ITEM id=8b9b79df7affb756 ===
Gold sentences and facts:
Sentence 0: Giovanni "Tinto" Brass (born 26 March 1933) is an Italian filmmaker.
  Fact 0.0: Giovanni 'Tinto' Brass was born on 26 March 1933.
  Fact 0.1: Giovanni 'Tinto' Brass is an Italian filmmaker.
Sentence 1: Baltasar Kormákur Samper (born 27 February 1966) is an Icelandic actor, theater and film director, and film producer.
  Fact 1.0: Baltasar Kormakur Samper was born on 27 February 1966.
  Fact 1.1: Baltasar Kormakur Samper is an Icelandic actor.
  Fact 1.2: Baltasar Kormakur Samper is an Icelandic theater director.
  Fact 1.3: Baltasar Kormakur Samper is an Icelandic film director.
  Fact 1.4: Baltasar Kormakur Samper is an Icelandic film producer.

Retrieved items:
<item 1>
La vacanza
La vacanza (AKA Vacation) is a 1971 Italian drama film by Tinto Brass.

 It stars Vanessa Redgrave and Franco Nero.

 It premiered at the Venice Film Festival on 4 September 1971 where it was awarded the 'Best Italian Film' prize.

 This was followed by a theatrical release in Italy on 5 April 1972.

 A year earlier, Brass, Redgrave and Nero had worked together on the romantic drama, "Dropout".
</item 1>

<item 2>
Selkie (disambiguation)
A selkie is a mythological creature found in Faroese, Icelandic, Irish, and Scottish folklore.
</item 2>

<item 3>
Il disco volante
Il disco volante is a 1964 Italian comic science fiction film with mockumentary elements directed by Tinto Brass and starring Alberto Sordi.

 The film features the renowned comedian in four distinct roles as a dim-witted Carabinieri "brigadiere", a cheesepairing accountant, a decadent count, and an
alcoholic priest.

 Involving characters from different social strata, "Il disco volante" is effectively a satire of the Italian society, particularly the people of Brass's
adopted home province Veneto.
</item 3>

<item 4>
Contraband (2012 film)
Contraband is a 2012 American crime thriller film directed by Baltasar Kormákur, starring Mark Wahlberg, Kate Beckinsale, Ben Foster, Caleb Landry Jones,
Giovanni Ribisi, Lukas Haas, Diego Luna and J. K. Simmons.

 The film is a remake of the 2008 Icelandic film "Reykjavík-Rotterdam" which Baltasar Kormákur starred in.

 It was released on January 13, 2012 in the United States by Universal Pictures.
</item 4>

<item 5>
Baltasar Breki Samper
Baltasar Breki Samper (born 22 July 1989), sometimes referred to as Baltasar Breki Baltasarsson, is an Icelandic actor.

 He is the son of Icelandic director Baltasar Kormákur.

 Before graduating from the Icelandic Academy of the Arts in 2015 Samper helped his father on several films as second assistant director.

 He is known for his role as Hjörtur in the Icelandic TV series "Trapped".
</item 5>

<item 6>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 6>

<item 7>
Henrik Dorsin
Per "Henrik" Dorsin (born 20 November 1977) is a Swedish actor, comedian, singer and revue-artist.

 Dorsin started his career as an extra in the 1995 film Vinterviken.

 He started his television career in the satire-show Detta har hänt in 1998.

 He then worked as a revue-artist and dramatist, he produced the revue Slängar av sleven, and has participated in shows with the theater group Stockholms
blodbad.

 He also worked with the SVT entertainment show Säpop, and he has been part of the TV4 comedy show "Parlamentet".

 In 2007 he won the Karamelodiktstipendiet by Povel Ramel.

 In 2014 Dorsin toured with the comedy play "Henrik Dorsin - näktergalen från Holavedsvägen".

 And since 2014 Dorsin runs the theater Scalateatern in Stockholm.
</item 7>

<item 8>
Stjórnin
Stjórnin comprised two singers, Grétar Örvarsson, born July 11, 1959 and Sigríður Beinteinsdóttir, born July 24, 1962.

 Together they represented Iceland at the Eurovision Song Contest 1990 held in Zagreb.

 Their entry, "Eitt lag enn" was placed fourth out of 22 songs.

 Both singers were later members of another Eurovision group Heart 2 Heart who represented Iceland in 1992 with the song "Nei eða já".

 This entry was placed seventh out of 23 in Malmö.
</item 8>

<item 9>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 9>

<item 10>
Everest (2015 film)
Everest is a 2015 British-American biographical adventure film directed and co-produced by Baltasar Kormákur, co-produced by Tim Bevan, Eric Fellner, Nicky
Kentish Barnes, Tyler Thompson and Brian Oliver and written by William Nicholson and Simon Beaufoy, adapted from Beck Weathers' memoir "Left for Dead: My
Journey Home from Everest" (2000).

 It stars an ensemble cast of Jason Clarke, Josh Brolin, John Hawkes, Robin Wright, Michael Kelly, Sam Worthington, Keira Knightley, Emily Watson, and Jake
Gyllenhaal.

 It is based on the real events of the 1996 Mount Everest disaster, and focuses on the survival attempts of two expedition groups, one led by Rob Hall (Clarke)
and the other by Scott Fischer (Gyllenhaal).
</item 10>

<item 11>
Hoppípolla
"Hoppípolla" (] , "Hopp í polla" is Icelandic for "Hopping into puddles") is a song by Icelandic band Sigur Rós from their 2005 album "Takk...".

 It was released as the album's second single on 28 November 2005.

 The lyrics are mainly in Icelandic, with some nonsensical phrases, a "language" the band calls Vonlenska ("Hopelandic").

 Written with spaces, the song's title would be "Hoppa í polla" (the "—a" in "hoppa" is not pronounced).

 As with many of the band's songs, it was given a nickname in the early stages of writing.

 "Hoppípolla" was "The Money Song", as the band was certain they had written a song which would have commercial success.

 It is the band's most successful single, charting at #24 on the UK Singles Chart in May 2006.

 It is considered the most well known song within its genre.
</item 11>

<item 12>
Trasgredire
Trasgredire (Transgressing or Cheeky) is a 2000 sex comedy directed by Tinto Brass, with Yuliya Mayarchuk in the lead role.

 Certain parallelisms are drawn between "Nerosubianco" (1969), another Tinto Brass film set in London.
</item 12>

<item 13>
Marcus Birro
Marcus Birro (born 15 June 1972 in Gothenburg, Sweden) is a Swedish-Italian (Italian citizen) poet, author and columnist and former frontman of cult punk band
The Christer Petterssons. Birro blogged at Expressen and was a presenter on at Sveriges Radio Östergötland, where he was the host of "Karlavagnen" on Sveriges
Radio P4.

 He is the brother of author Peter Birro.

 Marcus Birro lives in Södermalm, is divorced from his wife of 4 years, they have two children together.

 In 2015, Birro told the press about his ongoing relationship with a married woman, Micaela Kinnunen, wife of politician Martin Kinnunen, and later Kinnunen
confirmed the relationship and her divorce via her Facebook page.
</item 13>

<item 14>
John Steiner
He found himself in demand in Italy and moved there, appearing in a great number of Italian exploitation and B-films including police actioners ("Violent
Rome"), westerns ("Mannaja"), war films ("The Last Hunter"), nazisploitation ("Deported Women of the SS Special Section"), sci-fi adventure films ("Yor, the
Hunter from the Future"), and horror films, such as Mario Bava's "Shock", Dario Argento's "Tenebrae", and Ruggero Deodato's "Body Count".

 He also became a favourite of famed Italian filmmaker Tinto Brass, featuring in "Salon Kitty", the infamous "Caligula", "Action", and "Paprika".
</item 14>

<item 15>
Gaahl
Kristian Eivind Espedal (born 7 August 1975), better known by his stage name Gaahl, is a Norwegian vocalist and artist.

 He is best known as the former frontman of Norwegian black metal band Gorgoroth.

 He is also the founder and frontman of Trelldom and Gaahlskagg.

 Since leaving Gorgoroth he has been involved with God Seed, Wardruna, and Gaahls Wyrd.

 He was the focus of the documentary "True Norwegian Black Metal" and also appeared in the film "Flukt".
</item 15>

<item 16>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 16>

<item 17>
Fermo posta Tinto Brass
Fermo posta Tinto Brass is a 1995 Italian comedy film-erotic film directed by Tinto Brass and set in vignettes.
</item 17>

<item 18>
Tinto Brass
Giovanni "Tinto" Brass (born 26 March 1933) is an Italian filmmaker.

 In the 1960s and 1970s, he directed many critically acclaimed avant-garde films of various genres.

 Today, he is mainly known for his later work in the erotic genre, with films such as "Caligula", "Così fan tutte" (released under the English title "All Ladies
Do It"), "Paprika", "Monella" ("Frivolous Lola") and "Trasgredire".
</item 18>

<item 19>
Dropout (1970 film)
Dropout is a 1970 Italian romantic drama directed by Tinto Brass.

 It stars real-life couple, Franco Nero and Vanessa Redgrave.

 They also worked with Brass a year later on the drama, "La vacanza".

 "Dropout" was released in France on December 18, 1970, followed by a theatrical release in Italy on February 22, 1971.
</item 19>

<item 20>
Baltasar Kormákur
Baltasar Kormákur Samper (born 27 February 1966) is an Icelandic actor, theater and film director, and film producer.

 He is best known for directing the films "101 Reykjavík", "Hafið", "A Little Trip to Heaven" (starring Julia Stiles and Forest Whitaker), a film based on the
book "Mýrin" "(Jar City)" by Arnaldur Indriðason, "Contraband", "2 Guns" (starring Mark Wahlberg and Denzel Washington) and "Everest".

 His father is the Spanish painter Baltasar Samper and actor Baltasar Breki Samper is his son.
</item 20>
=== END ITEM id=8b9b79df7affb756 ===

=== ITEM id=87f41c3113285a3c ===
Gold sentences and facts:
Sentence 0: Bay of Montevideo
  Fact 0.0: Bay of Montevideo

Retrieved items:
<item 1>
Sub-Saharan Africa
Peninsula Bellarine Peninsula Mount Henry Peninsula Melanesia Islands Region Bismarck Archipelago Solomon Islands Archipelago Fiji New Caledonia Papua New
Guinea Vanuatu Micronesia Caroline Islands Federated States of Micronesia Palau Guam Kiribati Marshall Islands Nauru Northern Mariana Islands Wake Island
Polynesia Easter Island Hawaiian Islands Cook Islands French Polynesia Austral Islands Gambier Islands Marquesas Islands Society Islands Tuamotu Kermadec
Islands Mangareva Islands Samoa Tokelau Tonga Tuvalu Ring of Fire Regions of South America East Amazon basin Atlantic Forest Caatinga Cerrado North Caribbean
South America West Indies Los Llanos The Guianas Amazon basin Amazon rainforest Gulf of Paria Paria Peninsula Paraguaná Peninsula Orinoco Delta South Tierra del
Fuego Patagonia Pampas Pantanal Gran Chaco Chiquitano dry forests Valdes Peninsula West Andes Tropical Andes Wet Andes Dry Andes Pariacaca mountain range
Altiplano Atacama Desert Latin Hispanic American Cordillera Ring of Fire LAC Polar regions Antarctic Antarctic Peninsula East Antarctica West Antarctica Eklund
Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic
</item 1>

<item 2>
Ring of Fire
Islands Nauru Northern Mariana Islands Wake Island Polynesia Easter Island Hawaiian Islands Cook Islands French Polynesia Austral Islands Gambier Islands
Marquesas Islands Society Islands Tuamotu Kermadec Islands Mangareva Islands Samoa Tokelau Tonga Tuvalu Ring of Fire Regions of South America East Amazon basin
Atlantic Forest Caatinga Cerrado North Caribbean South America West Indies Los Llanos The Guianas Amazon basin Amazon rainforest Gulf of Paria Paria Peninsula
Paraguaná Peninsula Orinoco Delta South Tierra del Fuego Patagonia Pampas Pantanal Gran Chaco Chiquitano dry forests Valdes Peninsula West Andes Tropical Andes
Wet Andes Dry Andes Pariacaca mountain range Altiplano Atacama Desert Latin Hispanic American Cordillera Ring of Fire LAC Polar regions Antarctic Antarctic
Peninsula East Antarctica West Antarctica Eklund Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic
Archipelago Finnmark Greenland Northern Canada Northwest Territories Nunavik Nunavut Russian Arctic Sakha Sápmi Yukon North American Arctic Earth 's oceans and
seas Arctic Ocean Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East
</item 2>

<item 3>
Category:Bodies of water of Uruguay
Category : Bodies of water of Uruguay - wikipedia Help Category : Bodies of water of Uruguay Jump to : navigation , search Wikimedia Commons has media related
to Bodies of water in Uruguay . This category has the following 4 subcategories , out of 4 total . ► Bays of Uruguay ‎ ( 1 P ) ► Lakes of Uruguay ‎ ( 5 P ) ►
Rivers of Uruguay ‎ ( 2 C , 35 P ) ► Springs of Uruguay ‎ ( 1 P ) Pages in category `` Bodies of water of Uruguay '' This category contains only the following
page . This list may not reflect recent changes ( learn more ) . Bay of Montevideo Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Category:Bodies_of_water_of_Uruguay&oldid=756422847 '' Categories : Landforms of Uruguay Bodies of water by country
Water in Uruguay Bodies of water of South America by country Talk Help About Wikipedia Azərbaycanca Deutsch فارسی 한국어 Magyar Português Türkçe اردو Edit links
This page was last edited on 24 December 2016 , at 03 : 52 . About Wikipedia
</item 3>

<item 4>
Ring of Fire
seas Arctic Ocean Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East Siberian Sea Greenland Sea Gulf of Boothia Kara Sea Laptev Sea Lincoln Sea Prince
Gustav Adolf Sea Pechora Sea Queen Victoria Sea Wandel Sea White Sea Atlantic Ocean Adriatic Sea Aegean Sea Alboran Sea Archipelago Sea Argentine Sea Baffin Bay
Balearic Sea Baltic Sea Bay of Biscay Bay of Bothnia Bay of Campeche Bay of Fundy Black Sea Bothnian Sea Caribbean Sea Celtic Sea English Channel Foxe Basin
Greenland Sea Gulf of Bothnia Gulf of Finland Gulf of Lion Gulf of Guinea Gulf of Maine Gulf of Mexico Gulf of Saint Lawrence Gulf of Sidra Gulf of Venezuela
Hudson Bay Ionian Sea Irish Sea Irminger Sea James Bay Labrador Sea Levantine Sea Libyan Sea Ligurian Sea Marmara Sea Mediterranean Sea Myrtoan Sea North Sea
Norwegian Sea Sargasso Sea Sea of Åland Sea of Azov Sea of Crete Sea of the Hebrides Thracian Sea Tyrrhenian Sea Wadden Sea Indian Ocean Andaman Sea Arabian Sea
Bali Sea Bay of Bengal Flores Sea Great Australian Bight Gulf of Aden Gulf of Aqaba Gulf of
</item 4>

<item 5>
Cuban War of Independence
) Jamaica ( 1655 ) Canary Islands ( 1657 ) Jamaica ( 1657 ) Jamaica ( 1658 ) North America ( 1702 -- 13 ) Chiloé ( 1712 ) Bahamas ( 1720 ) Banda Oriental ( 1735
-- 37 ) North America ( 1739 -- 48 ) Sacramento ( 1762 -- 63 ) Cuba ( 1762 ) Nicaragua ( 1762 ) Philippines ( 1762 ) Sacramento ( 1776 -- 77 ) North America (
1779 -- 83 ) Americas ( 1796 -- 1808 ) Río de la Plata ( 1806 -- 07 ) Ecuador ( 1809 ) Peru ( 1811 -- 24 ) Bolivia ( 1809 -- 25 ) Florida ( 1810 ) Paraguay (
1810 -- 11 ) Argentina ( 1810 -- 18 ) Mexico ( 1810 -- 21 ) Chile ( 1810 -- 26 ) El Salvador ( 1811 ) Uruguay ( 1811 ) Venezuela ( 1811 -- 23 ) Colombia ( 1815
-- 16 ) Colombia ( 1819 -- 20 ) Ecuador (
</item 5>

<item 6>
Pan-American Highway
Other branches probably exist across the center of South America . Almost all Pan-American sections in Gran Buenos Aires are modern and fast main highways West
Access to Buenos Aires Brazil and Uruguay ( edit ) A continuation of the Pan-American Highway to the Brazilian cities of São Paulo and Rio de Janeiro uses a
ferry from Buenos Aires to Colonia in Uruguay and Uruguay Highway 1 to Montevideo . Uruguay Highway 9 and Brazil Highway 471 route to near Pelotas , from where
Brazil Highway 116 leads to Brazilian main cities . Guyana , Suriname and French Guyana ( edit ) The highway does not have official segments to Belize , Guyana
, Suriname and French Guiana , nor to any of the island nations in the Americas . However , highways from Venezuela link to Brazilian Trans - Amazonian highway
that provides a southwest entrance to Guyana , route to the coast , and follow a coastal route through Suriname to French Guiana . West Indies section ( edit )
Plans have been discussed for including the West Indies in the Pan American Highway system . According to these , a system of ferries would be established to
connect terminal points of the highway .
</item 6>

<item 7>
FIFA World Cup hosts
The original bid logo for the Uruguay - Argentina World Cup Bid . Confirmed 2030 bids : CONMEBOL : Uruguay / Argentina / Paraguay : Uruguay -- Argentina --
Paraguay 2030 FIFA World Cup bid Expressed interest in bidding : UEFA : England : England 2030 FIFA World Cup bid 2034 FIFA World Cup ( edit ) Main article :
2034 FIFA World Cup The first bid for the 2034 FIFA World Cup has been proposed as a collective bid by the members of the Association of Southeast Asian Nations
. The idea of a combined ASEAN bid had been mooted as early as January 2011 , when the Football Association of Singapore 's then - President , Zainudin Nordin ,
said in a statement that the proposal had been made at an ASEAN Foreign Ministers meeting . In 2013 , Nordin and Special Olympics Malaysia President , Datuk
Mohamed Feisol Hassan , recalled the idea for ASEAN to jointly host a World Cup . Under FIFA rules as of 2017 , the 2030 World Cup can not be held in Asia ( AFC
) as Asian Football Confederation members are excluded from the bidding following the selection of Qatar in 2022 .
</item 7>

<item 8>
Dead Sea
Peninsula Orinoco Delta South Tierra del Fuego Patagonia Pampas Pantanal Gran Chaco Chiquitano dry forests Valdes Peninsula West Andes Tropical Andes Wet Andes
Dry Andes Pariacaca mountain range Altiplano Atacama Desert Latin Hispanic American Cordillera Ring of Fire LAC Polar regions Antarctic Antarctic Peninsula East
Antarctica West Antarctica Eklund Islands Ecozone Extreme points Islands Arctic Arctic Alaska British Arctic Territories Canadian Arctic Archipelago Finnmark
Greenland Northern Canada Northwest Territories Nunavik Nunavut Russian Arctic Sakha Sápmi Yukon North American Arctic Earth 's oceans and seas Arctic Ocean
Amundsen Gulf Barents Sea Beaufort Sea Chukchi Sea East Siberian Sea Greenland Sea Gulf of Boothia Kara Sea Laptev Sea Lincoln Sea Prince Gustav Adolf Sea
Pechora Sea Queen Victoria Sea Wandel Sea White Sea Atlantic Ocean Adriatic Sea Aegean Sea Alboran Sea Archipelago Sea Argentine Sea Baffin Bay Balearic Sea
Baltic Sea Bay of Biscay Bay of Bothnia Bay of Campeche Bay of Fundy Black Sea Bothnian Sea Caribbean Sea Celtic Sea English Channel Foxe Basin Greenland Sea
Gulf of Bothnia Gulf of
</item 8>

<item 9>
Roosevelt Corollary
Central Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia Brazil Chile
Colombia Ecuador Guyana Paraguay Peru Suriname Uruguay Venezuela Asia Central Kazakhstan Kyrgyzstan Tajikistan Turkmenistan Uzbekistan East China Hong Kong
Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives Nepal Pakistan ( military relations ) Sri Lanka Southeast
Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel
military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab Emirates Yemen Europe East Belarus Bulgaria Czech Republic
Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland Latvia Lithuania Norway Sweden United Kingdom South Andorra
Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San Marino Serbia Slovenia Spain Vatican City West Austria
Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji Kiribati Marshall Islands Micronesia Nauru New Zealand
Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii Republic of Texas Russian Empire Soviet Union Multilateral
relations Arab League Commonwealth of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines
,
</item 9>

<item 10>
Dead Sea
New Caledonia Solomon Islands ( archipelago ) Vanuatu Kula Gulf Australia Capital Country Eastern Australia Lake Eyre basin Murray -- Darling basin Northern
Australia Nullarbor Plain Outback Southern Australia Maralinga Sunraysia Great Victoria Desert Gulf of Carpentaria Gulf St Vincent Lefevre Peninsula Fleurieu
Peninsula Yorke Peninsula Eyre Peninsula Mornington Peninsula Bellarine Peninsula Mount Henry Peninsula Melanesia Islands Region Bismarck Archipelago Solomon
Islands Archipelago Fiji New Caledonia Papua New Guinea Vanuatu Micronesia Caroline Islands Federated States of Micronesia Palau Guam Kiribati Marshall Islands
Nauru Northern Mariana Islands Wake Island Polynesia Easter Island Hawaiian Islands Cook Islands French Polynesia Austral Islands Gambier Islands Marquesas
Islands Society Islands Tuamotu Kermadec Islands Mangareva Islands Samoa Tokelau Tonga Tuvalu Ring of Fire Regions of South America East Amazon basin Atlantic
Forest Caatinga Cerrado North Caribbean South America West Indies Los Llanos The Guianas Amazon basin Amazon rainforest Gulf of Paria Paria Peninsula Paraguaná
Peninsula Orinoco Delta South Tierra del Fuego Patagonia Pampas Pantanal Gran
</item 10>

<item 11>
FIFA World Cup hosts
Under FIFA rules as of 2017 , the 2030 World Cup can not be held in Asia ( AFC ) because the Asian Football Confederation is excluded from the bidding following
the selection of Qatar in 2022 . Also in June 2017 , UEFA 's president Aleksander Čeferin stated that Europe ( UEFA ) will definitely fight for its right to
host the 2030 World Cup . The Uruguay -- Argentina bid would coincide with the centennial anniversary of the first FIFA World Cup final , and the bicentennial
of the first Constitution of Uruguay . The Uruguay - Argentina bid was officially confirmed on 29 July 2017 . Paraguay is aiming for joining the bid , but this
is not confirmed or discarded yet . The efforts for the inclusion of Paraguay in the bid caused discomfort in the Uruguayan Football Association , and Wilmar
Valdéz ( AUF president ) accused some insistence of the Conmebol although it is not official that Paraguay joins the event . Chile also wants to organize the
World Cup with Uruguay and Argentina . A joint bid was announced by the Argentine Football Association and the Uruguayan Football Association on 29 July 2017 .
</item 11>

<item 12>
Dead Sea
Basin High Desert Monterey Peninsula Upper Peninsula of Michigan Lower Peninsula of Michigan Virginia Peninsula Keweenaw Peninsula Middle Peninsula Delmarva
Peninsula Alaska Peninsula Kenai Peninsula Niagara Peninsula Beringia Belt regions Bible Belt Black Belt Corn Belt Cotton Belt Frost Belt Rice Belt Rust Belt
Sun Belt Snow Belt Latin Northern Mexico Baja California Peninsula Gulf of California Colorado River Delta Gulf of Mexico Soconusco Tierra Caliente La Mixteca
La Huasteca Bajío Valley of Mexico Mezquital Valley Sierra Madre de Oaxaca Yucatán Peninsula Basin and Range Province Western Caribbean Zone Isthmus of Panama
Gulf of Panama Pearl Islands Azuero Peninsula Mosquito Coast West Indies Antilles Greater Antilles Lesser Antilles Leeward Leeward Antilles Windward Lucayan
Archipelago Southern Caribbean Aridoamerica Mesoamerica Oasisamerica Northern Middle Anglo Latin French Hispanic American Cordillera Ring of Fire LAC Regions of
Oceania Australasia Gulf of Carpentaria New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula New
Zealand South Island North Island Coromandel Peninsula Zealandia New Caledonia Solomon Islands ( archipelago ) Vanuatu Kula Gulf Australia Capital Country
</item 12>

<item 13>
FIFA World Cup hosts
Before Uruguay and Argentina played out a goalless draw in Montevideo , FC Barcelona players Luis Suárez and Lionel Messi promoted the bid with commemorative
shirts . On 31 August 2017 , it was suggested Paraguay would join as a third host . CONMEBOL , the South American confederation , confirmed the joint three -
way bid in September 2017 . English FA vice chairman David Gill has proposed that his country could potentially bid for 2030 , provided that the bidding process
is made more transparent . `` England is one of few countries that could stage even a 48 - nation event in its entirety , while Football Association chief
executive Martin Glenn made it clear earlier this year bidding for 2030 was an option . '' In June 2017 , UEFA stated that `` it would support a pan-British bid
for 2030 or even a single bid from England . '' Moreover , a possible English bid for 2030 was also backed by the German Football Association . It is expected
that countries from `` South America ( CONMEBOL ) and Europe ( UEFA ) will likely to be in a bid competition for 2030 . ''
</item 13>

<item 14>
Ring of Fire
Bay of Bengal Flores Sea Great Australian Bight Gulf of Aden Gulf of Aqaba Gulf of Khambhat Gulf of Kutch Gulf of Oman Gulf of Suez Java Sea Laccadive Sea
Mozambique Channel Persian Gulf Red Sea Timor Sea Pacific Ocean Arafura Sea Banda Sea Bering Sea Bismarck Sea Bohai Sea Bohol Sea Camotes Sea Celebes Sea Ceram
Sea Chilean Sea Coral Sea East China Sea Gulf of Alaska Gulf of Anadyr Gulf of California Gulf of Carpentaria Gulf of Fonseca Gulf of Panama Gulf of Thailand
Gulf of Tonkin Halmahera Sea Koro Sea Mar de Grau Molucca Sea Moro Gulf Philippine Sea Salish Sea Savu Sea Sea of Japan Sea of Okhotsk Seto Inland Sea Shantar
Sea Sibuyan Sea Solomon Sea South China Sea Sulu Sea Tasman Sea Visayan Sea Yellow Sea Southern Ocean Amundsen Sea Bellingshausen Sea Cooperation Sea Cosmonauts
Sea Davis Sea D'Urville Sea King Haakon VII Sea Lazarev Sea Mawson Sea Riiser - Larsen Sea Ross Sea Scotia Sea Somov Sea Weddell Sea Landlocked seas Aral Sea
Caspian Sea
</item 14>

<item 15>
Roosevelt Corollary
Roosevelt ( uncle ) Robert Roosevelt ( uncle ) James Dunwoody Bulloch ( half - uncle ) Irvine Bulloch ( uncle ) Theodore Douglas Robinson ( nephew ) Corinne
Robinson ( niece ) Anna Eleanor Roosevelt ( niece ) Hall Roosevelt ( nephew ) ← William McKinley William Howard Taft → Foreign relations of the United States
Bilateral relations Africa East Burundi Comoros Djibouti Eritrea Ethiopia Kenya Madagascar Malawi Mauritius Mozambique Rwanda Seychelles Somalia South Sudan
Tanzania Uganda Zambia Zimbabwe Middle Angola Cameroon Central African Republic Chad Democratic Republic of the Congo Republic of the Congo Equatorial Guinea
Gabon São Tomé and Príncipe North Algeria Egypt Libya Morocco Sudan Tunisia Southern Botswana Lesotho Namibia South Africa Swaziland West Benin Burkina Faso
Cape Verde Ivory Coast The Gambia Ghana Guinea Guinea - Bissau Liberia Mali Mauritania Niger Nigeria Senegal Sierra Leone Togo Americas Caribbean Aruba Barbados
Cayman Islands Cuba Dominica Dominican Republic Grenada Haiti Jamaica St. Kitts and Nevis St. Lucia St. Vincent and the Grenadines Trinidad and Tobago Central
Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia
</item 15>

<item 16>
Sub-Saharan Africa
Sea Myrtoan Sea North Sea Norwegian Sea Sargasso Sea Sea of Åland Sea of Azov Sea of Crete Sea of the Hebrides Thracian Sea Tyrrhenian Sea Wadden Sea Indian
Ocean Andaman Sea Arabian Sea Bali Sea Bay of Bengal Flores Sea Great Australian Bight Gulf of Aden Gulf of Aqaba Gulf of Khambhat Gulf of Kutch Gulf of Oman
Gulf of Suez Java Sea Laccadive Sea Mozambique Channel Persian Gulf Red Sea Timor Sea Pacific Ocean Arafura Sea Banda Sea Bering Sea Bismarck Sea Bohai Sea
Bohol Sea Camotes Sea Celebes Sea Ceram Sea Chilean Sea Coral Sea East China Sea Gulf of Alaska Gulf of Anadyr Gulf of California Gulf of Carpentaria Gulf of
Fonseca Gulf of Panama Gulf of Thailand Gulf of Tonkin Halmahera Sea Koro Sea Mar de Grau Molucca Sea Moro Gulf Philippine Sea Salish Sea Savu Sea Sea of Japan
Sea of Okhotsk Seto Inland Sea Shantar Sea Sibuyan Sea Solomon Sea South China Sea Sulu Sea Tasman Sea Visayan Sea Yellow Sea Southern Ocean Amundsen Sea
Bellingshausen Sea Cooperation Sea
</item 16>

<item 17>
Salton Sea
Baffin Bay Balearic Sea Baltic Sea Bay of Biscay Bay of Bothnia Bay of Campeche Bay of Fundy Black Sea Bothnian Sea Caribbean Sea Celtic Sea English Channel
Foxe Basin Greenland Sea Gulf of Bothnia Gulf of Finland Gulf of Lion Gulf of Guinea Gulf of Maine Gulf of Mexico Gulf of Saint Lawrence Gulf of Sidra Gulf of
Venezuela Hudson Bay Ionian Sea Irish Sea Irminger Sea James Bay Labrador Sea Levantine Sea Libyan Sea Ligurian Sea Marmara Sea Mediterranean Sea Myrtoan Sea
North Sea Norwegian Sea Sargasso Sea Sea of Åland Sea of Azov Sea of Crete Sea of the Hebrides Thracian Sea Tyrrhenian Sea Wadden Sea Indian Ocean Andaman Sea
Arabian Sea Bali Sea Bay of Bengal Flores Sea Great Australian Bight Gulf of Aden Gulf of Aqaba Gulf of Khambhat Gulf of Kutch Gulf of Oman Gulf of Suez Java
Sea Laccadive Sea Mozambique Channel Persian Gulf Red Sea Timor Sea Pacific Ocean Arafura Sea Banda Sea Bering Sea Bismarck Sea Bohai Sea Bohol Sea Camotes Sea
Celebes Sea Ceram Sea Chilean Sea Coral Sea East China Sea Gulf of Alaska
</item 17>

<item 18>
FIFA World Cup hosts
Retrieved 14 January 2017 . Jump up ^ `` UEFA will ' fight ' for Europe 's right to host 2030 World Cup '' . Retrieved 2 June 2017 . ^ Jump up to : Molestia en
Uruguay por video de Conmebol ( in Spanish ) Jump up ^ ElPais . `` Chile no se rinde con ser sede '' ( in Spanish ) . Retrieved 15 March 2018 . Jump up ^ Dudko
, James ( 29 July 2017 ) . `` Argentina , Uruguay Announce Bid to Host 2030 FIFA World Cup '' . Bleacher Report . Turner Broadcasting System . Jump up ^ Gadd ,
Mick ( 1 September 2017 ) . `` Lionel Messi and Luis Suarez campaign for Uruguay and Argentina 's 2030 World Cup bid before 0 - 0 draw '' . Daily Mirror . Jump
up ^ `` Es oficial : Paraguay se suma a la candidatura de Argentina y Uruguay para el Mundial 2030 '' ( It 's official : Paraguay adds itself to the Argentina
and Uruguay bid ) ( in Spanish ) .
</item 18>

<item 19>
Dead Sea
Sea Aegean Sea Alboran Sea Archipelago Sea Argentine Sea Baffin Bay Balearic Sea Baltic Sea Bay of Biscay Bay of Bothnia Bay of Campeche Bay of Fundy Black Sea
Bothnian Sea Caribbean Sea Celtic Sea English Channel Foxe Basin Greenland Sea Gulf of Bothnia Gulf of Finland Gulf of Lion Gulf of Guinea Gulf of Maine Gulf of
Mexico Gulf of Saint Lawrence Gulf of Sidra Gulf of Venezuela Hudson Bay Ionian Sea Irish Sea Irminger Sea James Bay Labrador Sea Levantine Sea Libyan Sea
Ligurian Sea Marmara Sea Mediterranean Sea Myrtoan Sea North Sea Norwegian Sea Sargasso Sea Sea of Åland Sea of Azov Sea of Crete Sea of the Hebrides Thracian
Sea Tyrrhenian Sea Wadden Sea Indian Ocean Andaman Sea Arabian Sea Bali Sea Bay of Bengal Flores Sea Great Australian Bight Gulf of Aden Gulf of Aqaba Gulf of
Khambhat Gulf of Kutch Gulf of Oman Gulf of Suez Java Sea Laccadive Sea Mozambique Channel Persian Gulf Red Sea Timor Sea Pacific Ocean Arafura Sea Banda Sea
Bering Sea Bismarck Sea Bohai Sea Bohol Sea Camotes Sea Celebes Sea
</item 19>

<item 20>
Sub-Saharan Africa
Tierra Caliente La Mixteca La Huasteca Bajío Valley of Mexico Mezquital Valley Sierra Madre de Oaxaca Yucatán Peninsula Basin and Range Province Western
Caribbean Zone Isthmus of Panama Gulf of Panama Pearl Islands Azuero Peninsula Mosquito Coast West Indies Antilles Greater Antilles Lesser Antilles Leeward
Leeward Antilles Windward Lucayan Archipelago Southern Caribbean Aridoamerica Mesoamerica Oasisamerica Northern Middle Anglo Latin French Hispanic American
Cordillera Ring of Fire LAC Regions of Oceania Australasia Gulf of Carpentaria New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head
Peninsula Gazelle Peninsula New Zealand South Island North Island Coromandel Peninsula Zealandia New Caledonia Solomon Islands ( archipelago ) Vanuatu Kula Gulf
Australia Capital Country Eastern Australia Lake Eyre basin Murray -- Darling basin Northern Australia Nullarbor Plain Outback Southern Australia Maralinga
Sunraysia Great Victoria Desert Gulf of Carpentaria Gulf St Vincent Lefevre Peninsula Fleurieu Peninsula Yorke Peninsula Eyre Peninsula Mornington Peninsula
Bellarine Peninsula Mount Henry Peninsula Melanesia Islands Region Bismarck Archipelago Solomon
</item 20>
=== END ITEM id=87f41c3113285a3c ===
