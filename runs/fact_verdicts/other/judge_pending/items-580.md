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

=== ITEM id=16f0c4d3c9dbed6f ===
Gold sentences and facts:
Sentence 0:  His primary jockey is Tony McCoy.
  Fact 0.0: The unnamed subject of this sentence has Tony McCoy as its primary jockey.
  Fact 0.1: Tony McCoy is a primary jockey.
Sentence 1:  Based in Ireland and the UK, McCoy rode a record 4,358 winners, and was Champion Jockey a record 20 consecutive times, every year he was a professional.
  Fact 1.0: Tony McCoy is based in Ireland and the UK.
  Fact 1.1: Tony McCoy rode a record 4,358 winners.
  Fact 1.2: Tony McCoy was Champion Jockey a record 20 consecutive times.
  Fact 1.3: Tony McCoy was Champion Jockey every year he was a professional.

Retrieved items:
<item 1>
Triple Crown Trophy
The Triple Crown Trophy is a silver trophy awarded to the winner of the United States Triple Crown of Thoroughbred Racing.

 The Triple Crown trophy has come to represent the pinnacle achievement in horseracing.

 Commissioned in 1950 by the Thoroughbred Racing Association, artisans at the world-famous Cartier Jewelry Company were charged with creating not just a trophy,
but a true work of art.

 The result was a three-sided vase, each face equally representing the three jewels of the crown, intending to capture the spirit of horseracing's most sought
after, and rarest, honor.

 The three sides are engraved with specific information from each of the three races; the Kentucky Derby, the Preakness Stakes and the Belmont Stakes.

 Upon completion of the first trophy it was awarded to the 1948 Triple Crown Winner Citation.

 Each year thereafter, retroactive trophies were presented to the first eight winners of the Triple Crown in reverse order until all of the previous winners or
their heirs were awarded.
</item 1>

<item 2>
German flat racing Champion Jockey
The Champion Jockey of flat racing in Germany is the jockey who has ridden the most winning horses during a season.

 The list of the Champion Jockey started 1870.

 The list below shows the Champion Jockey for each year since 1984.
</item 2>

<item 3>
British flat racing Champion Jockey
The Champion Jockey of flat racing in Great Britain is the jockey who has ridden the most winning horses during a season.

 The list below shows the Champion Jockey and the number of winners for each year since 1840.

 The seasonal record of jockeys' winners was published for the first time in 1846.

 The championship was sponsored for the first time in 2009 by online casino 32Red and is currently sponsored by Stobart Group.

 The 2016 title was determined by the number of winners ridden between 30 April and 15 October, in both turf and all-weather racing.

 Prior to 2015 the title was decided over the full length of the Flat turf season, from March to November, and carried no prize money to the winner.

 A prize of £25,000 to the champion jockey was also introduced as part of the 2015 changes.
</item 3>

<item 4>
Anthony Biddle (Paralympian)
Anthony John Biddle, OAM (born 18 June 1975) is an Australian Paralympic tandem cyclist and athlete.

 He was born in the New South Wales city of Gosford.

 He competed in athletics without winning any medals at the 1996 Atlanta Games and the 2000 Sydney Games.

 At the 2004 Athens Games, he switched to cycling and won a gold medal in the Men's 1 km Time Trial Tandem B1–3 event, for which he received a Medal of the
Order of Australia, and a bronze medal in the Men's Sprint Tandem B1–3 event.

 Kial Stewart was his pilot for both events.
</item 4>

<item 5>
Binomial pair
In linguistics, a binomial pair or binomial is a sequence of two or more words or phrases belonging to the same grammatical category, having some semantic
relationship and joined by some syntactic device such as "and" or "or".

 Examples in English include "through and through", "(without) let or hindrance", and "chalk and cheese".
</item 5>

<item 6>
Binocular (horse)
Binocular, foaled on March 17, 2004 in France, is a French thoroughbred retired racehorse, born to sire, Enrique and dam Bleu Ciel Et Blanc.

 He is owned by J. P. McManus and trained by Nicky Henderson.

 His primary jockey is Tony McCoy.
</item 6>

<item 7>
Fred Winter
Frederick Thomas Winter CBE (20 September 1926 – 5 April 2004) was a British National Hunt racing racehorse jockey and trainer.

 He was British jump racing Champion Jockey four times and British jump racing Champion Trainer eight times.

 He is the only person to have won the Cheltenham Gold Cup, Champion Hurdle and Grand National as both jockey and trainer.

 Winter won the Grand National four times, as a jockey in 1957 (Sundew) and 1962 (Kilmore), and as a trainer in 1965 (Jay Trump) and 1966 (Anglo).
</item 7>

<item 8>
Bart Cummings
James Bartholomew Cummings {'1': ", '2': ", '3': ", '4': "} (14 November 1927 – 30 August 2015), also known by his initials J. B. Cummings, was one of the most
successful Australian racehorse trainers.

 He was known as the "Cups King", referring to the Melbourne Cup, as he won 'the race that stops a nation' a record twelve times.

 During his lifetime Cummings was considered an Australian cultural icon and an Australian National Living Treasure.
</item 8>

<item 9>
John Biddle (yachting cinematographer)
John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.

 His films captured not only the technical aspects of sailing but also the human story in events as tranquil as a Nova Scotia cruise and as grand as the
America's Cup Races.
</item 9>

<item 10>
Tony McCoy
Sir Anthony Peter McCoy, OBE (born 4 May 1974), commonly known as A. P. McCoy or Tony McCoy, is a Northern Irish former horse racing jockey.

 Based in Ireland and the UK, McCoy rode a record 4,358 winners, and was Champion Jockey a record 20 consecutive times, every year he was a professional.

 He stands 1.78 m (5'10"), far taller than most jockeys.
</item 10>

<item 11>
Irish flat racing Champion Jockey
The Champion Jockey of flat racing in Ireland is the jockey who has ridden the most winning horses during a season.

 The list below shows the Champion Jockey for each year since 1950.
</item 11>

<item 12>
Ernest Piggott
Ernest "Ernie" Piggott (1878–1967) born Nantwich, Cheshire, England was a leading British jump racing jockey, whose family has become one of the leading
dynasties in British horseracing.

 He was three times Champion Jockey and three times Grand National winner.

 His son, (Ernest) Keith Piggott (1904–1993), was also a leading jump jockey and National-winning trainer, while his grandson is the 11-times British flat
racing Champion Jockey, Lester Piggott.
</item 12>

<item 13>
Jim O'Brien (American football)
Jim O'Brien (born February 2, 1947) is a former American football placekicker in the National Football League.

 He played for the Baltimore Colts from 1970 to 1972 and the Detroit Lions in 1973.

 He also played wide receiver, catching the bulk of his career passes during the 1972 season while still performing his kicking duties.

 His short career was less than stellar, posting a 55.6 percentage making 60 of 108 field goal attempts.

 His shining moment came in the closing moments of Super Bowl V in January 1971, where he kicked a 32-yard field goal with only five seconds remaining in the
game to break a tie and give the Colts the victory over the Dallas Cowboys 16–13.

 Before kicking the field goal, teammates saw that O'Brien was so nervous, he tried to take some of the artificial turf off the field to figure out the wind,
thinking the field was regular grass.

 Because of his singular moment kicking the Super Bowl-winning field goal, NFL Films named him the #9 "One-Hit Wonder" of all time.
</item 13>

<item 14>
Buster Parnell
Ryan Farnham "Buster" Parnell (c.1934 – 17 September 2017) was an Irish jockey who competed in Flat racing.

 Parnell was Irish flat racing Champion Jockey in 1969 and won three Irish Classic Races.

 He was born in Fulham and rode his first winner in 1950.

 He subsequently served in the Royal Air Force before returning to horse racing and becoming champion jockey in Denmark.

 He spent the majority of his career in Ireland.

 His son, David Parnell, was also a jockey.
</item 14>

<item 15>
Gordon Richards
Sir Gordon Richards (5 May 1904 – 10 November 1986) was an English jockey.

 He was the British flat racing Champion Jockey 26 times and is often considered the world's greatest ever jockey.

 He remains the only flat jockey to have been knighted.
</item 15>

<item 16>
1972 French Open – Men's Singles
Jan Kodes was the two-time defending champion, but lost in the quarterfinals to Patrick Proisy.
</item 16>

<item 17>
Irish jump racing Champion Jockey
The Champion Jockey of National Hunt racing in Ireland is the jockey who has ridden the most winning horses during a season.

 The list below shows the Champion Jockey for each year since 1947.

 The current champion, as of 2017, is Ruby Walsh.
</item 17>

<item 18>
1998 Stanley Cup Finals
Detroit coach Scotty Bowman won his eighth Stanley Cup in that capacity (having previously done so with the Montreal Canadiens in , , , , and , the Pittsburgh
Penguins in , and the Wings the previous year), tying him with former Canadiens coach Toe Blake for the record of most Cups won by a coach (which he would break
when he helped the Red Wings win the 2002 Cup).
</item 18>

<item 19>
K. M. Binu
Kalayathumkuzhi Mathews Binu (born 20 December 1980) is an Indian track and field athlete from Kerala who specializes in 400 metres and 800 metres.

 He holds the current 400 metres national record of 45.48 s set at the 2004 Athens Olympics on 20 August 2004.

 He broke the 44-year-old Olympics mark (by an Indian) held by Milkha Singh who set an Indian National Record with a timing of 45.73 s at the 1960 Rome
Olympics.

 He and his elder sister K. M. Beenamol made history when they became the first Indian siblings to win medals in a major international competition.

 They won medals at the Busan Asian Games (2002).

 While Binu won the men's 800 metres silver, his sister won the gold medal in the women's event.

 Binu received the Arjuna Award for the year 2006 for his achievements in the Indian athletics.
</item 19>

<item 20>
1982 US Open – Mixed Doubles
Anne Smith and Kevin Curren were the defending champions and won in the final 6–7, 7–6 (7–4), 7–6 (7–5) against Barbara Potter and Ferdi Taygan.
</item 20>
=== END ITEM id=16f0c4d3c9dbed6f ===

=== ITEM id=7c2e3ec20b7bfc13 ===
Gold sentences and facts:
Sentence 0: Andrew and Jeremy Get Married is a 2004 British documentary film written and directed by Don Boyd for the BBC.
  Fact 0.0: Andrew and Jeremy Get Married is a 2004 film.
  Fact 0.1: Andrew and Jeremy Get Married is a British documentary film.
  Fact 0.2: Andrew and Jeremy Get Married was written by Don Boyd.
  Fact 0.3: Andrew and Jeremy Get Married was directed by Don Boyd.
  Fact 0.4: Andrew and Jeremy Get Married was made for the BBC.
Sentence 1: The Last Lions is a 2011 African nature documentary film by National Geographic Society, videotaped and directed by Dereck and Beverly Joubert.
  Fact 1.0: The Last Lions is a 2011 film.
  Fact 1.1: The Last Lions is an African nature documentary film.
  Fact 1.2: The Last Lions is by the National Geographic Society.
  Fact 1.3: The Last Lions was videotaped by Dereck and Beverly Joubert.
  Fact 1.4: The Last Lions was directed by Dereck and Beverly Joubert.

Retrieved items:
<item 1>
Jack &amp; Diane (film)
Jack & Diane is a 2012 American romantic horror film written and directed by Bradley Rust Gray, and starring Riley Keough and Juno Temple.

 Olivia Thirlby and Ellen Page were originally cast for the lead roles in 2008 before the project was postponed.
</item 1>

<item 2>
Signs (film)
Signs is a 2002 American science fiction horror film written and directed by M. Night Shyamalan and executive produced by Shyamalan, Frank Marshall, Kathleen
Kennedy and Sam Mercer.

 A joint collective effort to commit to the film's production was made by Blinding Edge Pictures and The Kennedy/Marshall Company.

 It was commercially distributed by Touchstone Pictures theatrically, and by Touchstone Home Entertainment in home media format.

 Its story focuses on a former Episcopal priest named Graham Hess, played by Mel Gibson, who discovers a series of crop circles in his cornfield.

 Hess slowly discovers that the phenomena are a result of extraterrestrial life.

 It also stars Joaquin Phoenix, Rory Culkin, and Abigail Breslin.

 "Signs" explores faith, kinship, and extraterrestrials.
</item 2>

<item 3>
The Wolf of Wall Street (2013 film)
The film marks the director's fifth collaboration with DiCaprio, after "Gangs of New York" (2002), "The Aviator" (2004), "The Departed" (2006) and "Shutter
Island" (2010), as well as his second collaboration with Winter after the television series "Boardwalk Empire" (2010–14).
</item 3>

<item 4>
Get Married 3
Get Married 3 is an Indonesian romantic comedy directed by Monty Tiwa and released in 2011.

 A sequel to Hanung Bramantyo's "Get Married" and "Get Married 2", it stars Nirina Zubir and Fedi Nuril as a married couple attempting to raise their triplets
while under intense pressure from their family and friends.

 The film was a commercial success and received favourable reviews in "The Jakarta Post" and "Suara Karya".
</item 4>

<item 5>
Andrew and Jeremy Get Married
Andrew and Jeremy Get Married is a 2004 British documentary film written and directed by Don Boyd for the BBC.

 It tells the story of two Englishmen, Andrew Thomas and Jeremy Trafford, as they plan for their commitment ceremony.

 Originally commissioned for the "BBC Storyville" series, the film premiered at the 2004 Toronto International Film Festival.
</item 5>

<item 6>
Always a Bride (1953 film)
Always a Bride is a 1953 British comedy film directed by Ralph Smart and starring Peggy Cummins, Terence Morgan and Ronald Squire.

 The film's sets were designed by Maurice Carter.
</item 6>

<item 7>
Richard T. Jones
Richard Timothy Jones (born January 16, 1972), known professionally as Richard T. Jones, is an American actor.

 Jones is best known for his portrayals of Laveinio in the dramatic film "The Wood" and Mike of the dramatic films "Why Did I Get Married?

" and "Why Did I Get Married Too?

".
</item 7>

<item 8>
Aliens of the Deep
Aliens of the Deep is a 2005 documentary film, directed in part by James Cameron alongside fellow cameraman and friend Steven Quale, who would go on to direct
"Final Destination 5" six years later, and filmed in the IMAX 3D format.

 It was produced by Walden Media and Walt Disney Pictures.

 Cameron teams with NASA scientists to explore the Mid-Ocean Ridges, submerged chains of mountains in the Atlantic and Pacific oceans that are home to some of
the planet's more unusual forms of life.
</item 8>

<item 9>
Two Brides and a Baby
Two Brides and a Baby is a 2011 Nigerian romantic drama film directed by Teco Benson, starring Keira Hewatch, Kalu Ikeagwu, OC Ukeje, Chelsea Eze, Stella
Damasus-Aboderin and Okey Uzoeshi.

 It premiered on November 17, 2011.

 It received awards and nominations at Africa Movie Academy Awards, Best of Nollywood Awards and Africa Magic Viewers Choice Awards.
</item 9>

<item 10>
Bride and Prejudice
Bride and Prejudice is a 2004 romantic drama film directed by Gurinder Chadha.

 The screenplay by Chadha and Paul Mayeda Berges is a Bollywood-style adaptation of "Pride and Prejudice" by Jane Austen.

 It was filmed primarily in English, with some Hindi and Punjabi dialogue.

 The film released in the United States on 11 February 2005 and was well received by critics.
</item 10>

<item 11>
Betrayal (1929 film)
Betrayal was a 1929 drama film produced for Famous Players-Lasky and released by Paramount Pictures.

 The film is the last silent film directed by Lewis Milestone, the last silent performance by Gary Cooper, the last silent performance by Germany's Emil
Jannings, and the only onscreen pairing of Cooper and Jannings.

 It is considered a lost film.
</item 11>

<item 12>
The Bears and I
The Bears and I is a 1974 American drama film directed by Bernard McEveety and written by John Whedon.

 The film stars Patrick Wayne, Chief Dan George, Andrew Duggan, Michael Ansara and Robert Pine.

 The film was released on July 31, 1974, by Buena Vista Distribution.
</item 12>

<item 13>
Small Apartments
Small Apartments is a 2012 American comedy film directed by Jonas Åkerlund.

 It tells the story of Franklin Franklin, played by Matt Lucas, who by mistake kills his landlord, Mr. Olivetti, played by Peter Stormare.

 The cast co-stars Dolph Lundgren, Johnny Knoxville, James Caan, Billy Crystal, Juno Temple, Rebel Wilson, Saffron Burrows and Amanda Plummer.

 The screenplay was written by Chris Millis and adapted from his own novella.

 The film premiered at the South by Southwest Film Festival on March 10, 2012.
</item 13>

<item 14>
The Last Lions
The Last Lions is a 2011 African nature documentary film by National Geographic Society, videotaped and directed by Dereck and Beverly Joubert.

 It was shot at the Okavango Delta in Botswana.

 The film premiered at the Palm Springs International Film Festival in January 2011 and was released in select theaters on February 18, 2011.

 The film follows in the tradition of other National Geographic big cat films, such as "India: Land of the Tiger" and "Eye of the Leopard".
</item 14>

<item 15>
Deep Dark Canyon
Deep Dark Canyon is a 2012 American independent dramatic thriller film by husband and wife writer/director team Abe Levy and Silver Tree.

 The film stars Ted Levine, Nick Eversman and Spencer Treat Clark.

 The film was originally called "Lawless" and was shot on location in the rural town of Guerneville, California.
</item 15>

<item 16>
Some Kind of Fairy Tale
Some Kind of Fairy Tale is a 2012 novel by the British author Graham Joyce.

 A work of speculative fiction, it won the British Fantasy Society's Fantasy Novel of the Year award (the Robert Holdstock Award) in 2013.

 Film rights to the novel have been sold and a potential movie is in the development stage.
</item 16>

<item 17>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 17>

<item 18>
List of American films of 2004
A list of American films released in 2004. "

Million Dollar Baby" won the 2004 Academy Award for Best Picture and "Crash" won the 2005 Academy Award for Best Picture. "

The Aviator" won the BAFTA Award for Best Film and the Golden Globe Award for Best Motion Picture – Drama. "

Sideways" won the Golden Globe Award for Best Motion Picture – Musical or Comedy and the Satellite Award for Best Film – Musical or Comedy. "

Hotel Rwanda" won the Satellite Award for Best Film – Drama.
</item 18>

<item 19>
The Lion (2010 novel)
The Lion is a 2010 novel by American author Nelson DeMille.

 It is the fifth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "Wild Fire".

 The Lion is followed by DeMille’s 2012 novel, "The Panther".
</item 19>

<item 20>
The Little Foxes (film)
The Little Foxes (1941) is an American drama film directed by William Wyler.

 The screenplay by Lillian Hellman is based on her 1939 play of the same name.

 Hellman's ex-husband Arthur Kober, Dorothy Parker and her husband Alan Campbell contributed additional scenes and dialogue.
</item 20>
=== END ITEM id=7c2e3ec20b7bfc13 ===

=== ITEM id=4661a50776014368 ===
Gold sentences and facts:
Sentence 0: Third Generation ( GK Series ) Overview Production 2013 -- present Model years 2014 -- present Assembly Yorii , Japan Sumaré , Brazil Ayutthaya , Thailand Pingtung , Taiwan Karawang , Indonesia Malacca , Malaysia Guangzhou , China ( Guangqi Honda ) Celaya , Guanajuato , Mexico ( from Feb 2014 ) Tapukara , India ( from Jan 2015 ) Designer Riku Wada ( 2010 ) Body and chassis Related Honda City Honda HR - V Honda Freed Honda Shuttle Acura CDX Powertrain Engine 1.2 L L12B i - VTEC I4 petrol 1.3 L L13B Earth Dreams i - VTEC I4 1.5 L L15A I4 ( petrol ) 1.5 L L15B1 I4 ( petrol ) 1.5 L L15B Earth Dreams i - VTEC I4 1.5 L i - DTEC diesel Transmission 5 - speed manual ( China Only ) 6 - speed manual 7 - speed semi-automatic ( DCT ) CVT automatic Dimensions Wheelbase 2,530 mm ( 99.6 in ) Length 3,955 mm ( 155.7 in ) Width 1,695 mm ( 66.7 in ) Height 1,525 -- 1,550 mm ( 60.0 -- 61.0 in ) Curb weight 1,020 -- 1,080 kg ( 2,249 -- 2,381 lb ) 1,080 -- 1,170 kg ( 2,381 -- 2,579 lb ) ( Hybrid )
  Fact 0.0: The Third Generation (GK Series) has production from 2013 to the present.
  Fact 0.1: The Third Generation (GK Series) has model years from 2014 to the present.
  Fact 0.2: The Third Generation (GK Series) is assembled in Yorii, Japan.
  Fact 0.3: The Third Generation (GK Series) is assembled in Sumaré, Brazil.
  Fact 0.4: The Third Generation (GK Series) is assembled in Ayutthaya, Thailand.
  Fact 0.5: The Third Generation (GK Series) is assembled in Pingtung, Taiwan.
  Fact 0.6: The Third Generation (GK Series) is assembled in Karawang, Indonesia.
  Fact 0.7: The Third Generation (GK Series) is assembled in Malacca, Malaysia.
  Fact 0.8: The Third Generation (GK Series) is assembled in Guangzhou, China (Guangqi Honda).
  Fact 0.9: The Third Generation (GK Series) is assembled in Celaya, Guanajuato, Mexico, from February 2014.
  Fact 0.10: The Third Generation (GK Series) is assembled in Tapukara, India, from January 2015.
  Fact 0.11: The Third Generation (GK Series) was designed by Riku Wada in 2010.
  Fact 0.12: The Third Generation (GK Series) is related to the Honda City.
  Fact 0.13: The Third Generation (GK Series) is related to the Honda HR-V.
  Fact 0.14: The Third Generation (GK Series) is related to the Honda Freed.
  Fact 0.15: The Third Generation (GK Series) is related to the Honda Shuttle.
  Fact 0.16: The Third Generation (GK Series) is related to the Acura CDX.
  Fact 0.17: The Third Generation (GK Series) has a 1.2 L L12B i-VTEC I4 petrol engine.
  Fact 0.18: The Third Generation (GK Series) has a 1.3 L L13B Earth Dreams i-VTEC I4 engine.
  Fact 0.19: The Third Generation (GK Series) has a 1.5 L L15A I4 petrol engine.
  Fact 0.20: The Third Generation (GK Series) has a 1.5 L L15B1 I4 petrol engine.
  Fact 0.21: The Third Generation (GK Series) has a 1.5 L L15B Earth Dreams i-VTEC I4 engine.
  Fact 0.22: The Third Generation (GK Series) has a 1.5 L i-DTEC diesel engine.
  Fact 0.23: The 5-speed manual transmission is available in China only.
  Fact 0.24: The Third Generation (GK Series) has a 6-speed manual transmission.
  Fact 0.25: The Third Generation (GK Series) has a 7-speed semi-automatic (DCT) transmission.
  Fact 0.26: The Third Generation (GK Series) has a CVT automatic transmission.
  Fact 0.27: The Third Generation (GK Series) has a wheelbase of 2,530 mm (99.6 in).
  Fact 0.28: The Third Generation (GK Series) has a length of 3,955 mm (155.7 in).
  Fact 0.29: The Third Generation (GK Series) has a width of 1,695 mm (66.7 in).
  Fact 0.30: The Third Generation (GK Series) has a height of 1,525 to 1,550 mm (60.0 to 61.0 in).
  Fact 0.31: The Third Generation (GK Series) has a curb weight of 1,020 to 1,080 kg (2,249 to 2,381 lb).
  Fact 0.32: The hybrid version of the Third Generation (GK Series) has a curb weight of 1,080 to 1,170 kg (2,381 to 2,579 lb).

Retrieved items:
<item 1>
Honda Fit
This was the only engine available in the American market . A five - speed manual , five - speed automatic ( 4WD only ) and CVT transmission were available .
The chassis was re-engineered , with structural rigidity increased by 164 percent over the first generation Fit . `` We are very aware that the predecessor was
a little firm , so we spent a lot of time fixing that . But we believe we 've got it just right now . '' -- Hitomi The second generation Fit featured improved
ride and handling . By 2012 , the Honda Fit was produced in 12 countries , including Japan , Brazil , China , India and Indonesia . Fit hybrid ( 2010 ) ( edit )
Sales of the Fit Hybrid began in Japan in October 2010 . The hybrid version started at ¥ 1.59 million ( around US $20,000 ) , the lowest price for a gasoline -
hybrid electric vehicle sold in Japan . The Fit Hybrid featured a 1.3 - litre engine and electric motor , with an estimated fuel economy of 3.3 litres per 100
kilometres ( 86 mpg ; 71 mpg ) measured in accordance with Japanese 10 -- 15 cycle .
</item 1>

<item 2>
Honda Fit
525 -- 1,550 mm ( 60.0 -- 61.0 in ) Curb weight 1,020 -- 1,080 kg ( 2,249 -- 2,381 lb ) 1,080 -- 1,170 kg ( 2,381 -- 2,579 lb ) ( Hybrid ) The third generation
Fit retains the overall design concept of previous generations , notably the center - located fuel tank and multi-configuration interior concept , marketed as
Magic Seating . Honda 's all - new `` Global Small Car Platform '' employing ultra-high strength 780 MPa yield steel for 27 % of its bodywork -- and a shorter
overall length ( - 1.6 inches ) , longer wheelbase ( + 1.2 inch ) increased rear legroom ( + 4.8 inches ) and increased passenger volume ( + 4.9 cu ft )
compared to its previous generation . Body panels are both welded and bolted to the frame in a hybrid monocoque and spaceframe fusion -- and rear torsion beam
suspension is more compact , no longer using an anti-sway bar to maximize interior and cargo space . The HR - V shares its platform with the Fit .
</item 2>

<item 3>
Honda Fit
National Highway Traffic Safety Administration ( NHTSA ) crash test ratings . The engine is a 1.5 L ( 92 cu in ) i - VTEC 4 - cylinder with 117 horsepower at
6600 rpm mated to a five - speed manual transmission or a five - speed automatic transmission . The second generation Honda Fit went on sale in North America
around August 26 , 2008 , for the 2009 model year . It was considered the most expensive within the subcompact class when equipped as such , but was also
described as modestly priced . It was reported in September 2009 that Honda is considering producing the Fit in North America in response to the increasing
strength of the Japanese yen against the U.S. dollar . For the 2011 models , Vehicle Stability Assist , cruise control , remote entry and USB audio interface
became standard across all trim levels . In addition , the Fit Sport now comes with carpeted floor mats .
</item 3>

<item 4>
Honda Fit
Honda Private Limited ( 70 % ) Dongfeng Honda ( 50 % ) GE Honda Aero Engines ( 50 % ) Guangqi Honda ( 50 % ) Everus Mobilityland ( 100 % ) Aircraft MH01 MH02 HA
- 420 Honda Cars Accord Accord Hybrid Amaze Brio / Brio Satya City / Grace / Greiz Civic Civic Si Civic Type R Crider Clarity Elipe Fit / Jazz Gienia Legend N -
Box N - One NSX Robins S660 Spirior Pickup trucks Acty Ridgeline Crossovers / SUVs Avancier / UR - V BR - V CR - V Pilot / MR - V Vezel / HR - V / XR - V Vans
Acty Freed Jade Mobilio Odyssey ( International ) / Elysion Odyssey ( North America ) Shuttle Stepwgn Tambor Vamos / Vamos Hobio Historic and discontinued 1300
Airwave / Partner Ascot Avancier Ballade Beat Capa City / Jazz Civic Hybrid Civic GX CR - X CR - X del Sol CR - Z Crossroad Crosstour Concerto Domani Doal
Element Elysion EV Plus FR - V Horizon Inspire Insight Integra Life Dunk Life Lily Logo Mobilio Spike
</item 4>

<item 5>
Honda Fit
Gawker Media . Retrieved 2008 - 03 - 19 . Jump up ^ Bell , Damon . `` The Consumer Guide to 2009 Subcompact Cars '' . Consumer Guide Automotive . HowStuffWorks
. Archived from the original on 2009 - 08 - 30 . Retrieved 2009 - 08 - 25 . The most expensive subcompact , the top - trim - level Honda Fit with an optional
navigation system , has a still - modest base price of $18,760 . Jump up ^ `` Honda Fit production could shift to Ohio '' . The Columbus Dispatch . Archived
from the original on 2013 - 01 - 21 . Retrieved 2009 - 10 - 22 . Jump up ^ `` 2011 Honda Fit Receives More Standard Features ; VSA Added to All Models '' .
theautochannel.com . Jump up ^ `` 2009 Honda Fit Review '' . JB car pages . Retrieved 2009 - 03 - 09 . Jump up ^ `` 2012 Honda Fit Receives Updates and More
Features '' ( Press release ) .
</item 5>

<item 6>
Honda Fit
All models feature ECON Mode for enhancing real - world fuel economy . Hybrid model has Eco Assist ( Ecological Drive Assist System ) to help the driver engage
in fuel - efficient driving practices . It went on sale on June 16 , 2011 , in Japan . The Fit Shuttle comes with a double - hinged two - piece load floor that
both allows access to an under - floor storage bin and also functions as a divider for the cargo area . Through better sound dampening and insulation , the Fit
Shuttle is pledged to be as quiet as a mid-size sedan . Japan JDM - spec interior Japanese sales began in October 2007 . Facelifted models , and the hybrid
version , arrived in October 2010 . Models available in Japan are the 1.3 L and 1.5 L variants consisting of the 13G , 15XH and the top - of - the - line RS .
In 2007 , aftermarket tuner Mugen , introduced a new line of accessories for the Japanese market 2008 Honda Fit . On 17 January 2008 , they introduced the Mugen
Fit F154SC at the 2008 Tokyo Auto Salon .
</item 6>

<item 7>
Electric car
However , in a collision , the occupants of a heavy vehicle will , on average , suffer fewer and less serious injuries than the occupants of a lighter vehicle ;
therefore , the additional weight brings safety benefits despite having a negative effect on the car 's performance . They also use up interior space if
packaged ineffectively . If stored under the passenger cell , not only is this not the case , they also lower the vehicles 's center of gravity , increasing
driving stability , thereby lowering the risk of an accident through loss of control . An accident in a 2,000 lb ( 900 kg ) vehicle will on average cause about
50 % more injuries to its occupants than a 3,000 lb ( 1,400 kg ) vehicle . In a single car accident , and for the other car in a two car accident , the
increased mass causes an increase in accelerations and hence an increase in the severity of the accident . Some electric cars use low rolling resistance tires ,
which typically offer less grip than normal tires . Many electric cars have a small , light and fragile body , though , and therefore offer inadequate safety
protection .
</item 7>

<item 8>
Honda Fit
A total of 56,432 Fits were sold in the United States in 2007 . The 2008 Honda Fit was largely unchanged from the 2007 with the exception of the TPMS and new
windshield wipers that abandon the large rubber blade design to a more traditional rigid plastic with thin rubber blade design . MSRP was also increased by
roughly US $100 . Total sales in the United States for the year were 79,794 , an increase of almost 41 % over previous year . Reception Honda marketed the Fit
as `` Small is the New Big '' . Car and Driver magazine described that `` ( n ) ot only is it endowed with an impressive array of standard features and an
upscale interior , but its dynamics rival the responses of cars with much fancier pedigrees and price tags . '' The magazine even cited its lane - change number
of 71.4 mph edged the best run by a Ferrari F430 Spider F1 tested . And the car was included in Car and Driver 's 10 Best Lists for three times . In May 2006 ,
Fit was placed first in a Car and Driver comparison of seven economy cars that included Nissan Versa and Toyota Yaris .
</item 8>

<item 9>
Honda Fit
Honda explained that `` econ '' mode will extend the driving range by 17 % compared to the normal mode ; in sport mode , the Fit EV imitates the acceleration of
a small car with a 2.0 - liter gasoline engine . The production version is equipped with a 20 kWh lithium - ion battery and 92 kW coaxial electric motor . The
new electric motor is up to 98 percent efficient , contrast to the typical 15 percent efficiency of a gasoline engine . Honda estimates the Fit EV range at 123
mi ( 198 km ) for city driving , and 76 mi ( 122 km ) for combined city and highway . The battery can be recharged in four hours from a 240 - volt outlet . In
July 2014 Honda announced the end of production of the Fit EV for the 2015 model , together with the Honda Insight hybrid and the Honda FCX Clarity hydrogen
fuel - cell car . A total of 1,070 new units were leased in the U.S. through April 2015 .
</item 9>

<item 10>
Honda Fit
Honda Fit - wikipedia Honda Fit Jump to : navigation , search Honda Fit Overview Manufacturer Honda Also called Honda Jazz Production 2001 -- present Body and
chassis Class Supermini ( B ) Body style 5 - door hatchback Layout Front - engine , front - wheel - drive or four - wheel - drive ( Japan ) Platform Honda
Global Small Car Chronology Predecessor Honda Logo Honda Capa Honda Civic ( hatchback only , North America until 2016 ) Honda S - MX The Honda Fit ( Japanese :
ホンダ ・ フィット , Honda Fitto ) , also marketed as the Honda Jazz ( Japanese : ホンダ ・ ジャズ , Honda Jazu ) , is a five - door , front - engine , front - wheel drive B -
segment subcompact car manufactured and marketed by Honda since 2001 and now in its third generation . Marketed worldwide and manufactured at ten plants in
eight countries , sales reached almost 5 million by mid-2013 .
</item 10>

<item 11>
Honda Fit
Overall height is unchanged , while interior height increased by . 3 in . Multi-mode seating and cargo configurations were retained ( US models were no longer
capable of Refresh / Relax Mode until the following gen ) , with redesigned headrests enabling more convenient folding of the rear seats . The cabin featured
greater interior volume , and boot capacity decreased from 21.3 to 20.6 cubic feet ( 0.58 m ) . Facelift Honda Jazz VTi ( Australia ) Two engines were offered
in the second generation Fit . A 1.3 L ( 79 cu in ) i - VTEC produces 98 hp ( 73 kW ) at 6,000 rpm and 98 lbf ⋅ ft ( 133 N ⋅ m ) at 4,500 rpm . This engine was
offered in both European and Asian markets . A 1.5 L ( 92 cu in ) i - VTEC engine was also offered and produces a maximum output of 117 hp ( 87 kW ) at 6,600
rpm and 106 lbf ⋅ ft ( 144 N ⋅ m ) at 4,800 rpm .
</item 11>

<item 12>
Honda Fit
Indonesia Santa Rosa , Philippines Guangzhou , China ( Guangqi Honda ) Sumaré , Brazil ( Honda Brazil ) Designer Mitsuhiro Honda ( 1999 ) Body and chassis
Related Honda Airwave Honda City / Fit Aria Powertrain Engine 1.2 L L12A I4 ( petrol ) 1.3 L L13A I4 ( petrol ) 1.5 L L15A I4 ( petrol ) Transmission 5 - speed
manual 5 - speed automatic CVT automatic Dimensions Wheelbase 2,450 mm ( 96.5 in ) Length 3,845 mm ( 151.4 in ) ( Worldwide ) 4,000 mm ( 157.4 in ) ( U.S. &
Canada ) Width 1,675 mm ( 65.9 in ) Height 1,525 mm ( 60.0 in ) Curb weight 1,084 kg ( 2,390 lb ) The Honda Fit debuted in June 2001 in Japan and immediately
became a big hit . At its introduction in 2001 , it won the Car of the Year Japan Award .
</item 12>

<item 13>
Honda Fit
( April 28 , 2014 ) . `` Smaller , Larger '' . Autoweek. 64 ( 9 ) : 28 . Jump up ^ `` Honda Jazz 2014 specifications ( Thailand ) '' ( PDF ) . Jump up ^ `` 2015
US - spec Honda Fit launched in Detroit '' . worldcarfans . Retrieved 2014 - 04 - 16 . ^ Jump up to : `` New Honda Fit introduced with `` Earth Dreams '' engine
, CVT , new body construction `` . sae.org . Jump up ^ `` Honda Fit specs in Japan '' . Retrieved 2014 - 04 - 16 . Jump up ^ `` Honda Worldwide - September 5 ,
2013 `` Honda to Release all - New Fit and Fit Hybrid in Japan '' `` . honda.com . Archived from the original on December 2 , 2013 . Jump up ^
http://www.extremetech.com/extreme/174741-2015-honda-fit-brings-more-tech-to-the-subcompact-market-navigation-for-60-anyone The 2015 Fit was manufactured in
Honda 's new Mexico plant .
</item 13>

<item 14>
Honda Fit
The base model receives body - color exterior mirrors ( previously black ) , standard security system and new wheel covers for 2012 . Canadian trims include the
DX ( two speakers , black door handles and side mirrors ) , DX - A ( adds factory - installed air conditioning ) , LX ( adds among other things , body - colored
door handles and side mirrors , 15 - inch lightweight alloy wheels from the 2006 -- 11 Civic Hybrid and DX - G , rear spoiler , power locks and remote entry ,
two speakers for a total of four , cruise control ) , and Fit Sport ( adds USB jack and Vehicle Stability Assist ) . The Fit Sport is similar to its American
counterpart , however a navigation system is not offered as an option . There are plans to build subcompact cars , which many rumoured to be Fit , in Honda 's
new plant in Mexico . NHTSA Crash Test Ratings : Frontal Driver and Passenger : Side Driver Impact : Side Rear Passenger Impact : Rollover : Brazil The Sumare -
built new Fit was introduced in October 2008 in Brazil at the Sao Paulo Auto Show .
</item 14>

<item 15>
Honda Fit
Retrieved 2009 - 12 - 11 . Jump up ^ James Healey ( Feb 28 , 2011 ) . `` Consumer Reports lauds Honda Fit for value , rips Jeep Wrangler '' . USA Today . Jump
up ^ `` Honda Fit tops list of best value cars '' . The Boston Globe . Mar 25 , 2012 . Archived from the original on July 9 , 2012 . Jump up ^ `` 2012 Best Cars
for Families Awards '' . U.S. News Rankings and Reviews . Retrieved 2012 - 04 - 01 . External links ( edit ) Look up fit in Wiktionary , the free dictionary .
Wikimedia Commons has media related to Honda Fit , Honda Jazz and Honda Fit EV . Fit / Jazz at Honda Worldwide Honda Electric Vehicles Honda Fit Hybrid video at
Honda World site Honda recalls since 1977 Honda Motor Company Divisions and subsidiaries Acura American Honda Honda Canada Canada Manufacturing Aircraft
Performance Development India Motorcycles Racing F1 Taiwan China ( 65 % ) UK Joint ventures and shareholdings Bangladesh Honda Private Limited ( 70 % ) Dongfeng
Honda ( 50 % ) GE Honda Aero
</item 15>

<item 16>
Honda Fit
In addition , the Fit Sport now comes with carpeted floor mats . As of the 2011 model year , the base Fit comes with a remote entry , 15 - inch wheels with
covers , power windows , power locks , cruise control , a tilt and telescoping steering wheel , a 160 - watt AM / FM / CD audio system with four speakers , a
USB audio interface , a 12 - volt power outlet , and other features . The Fit Sport adds a ground appearance package , 16 - inch ( 410 mm ) alloy wheels ,
paddle shifters , a navigation system , a security system , fog lights , chrome exhaust finisher , a leather - wrapped steering wheel , steering wheel - mounted
audio controls , floor mats , a 6 - speaker AM / FM / CD audio system , and other features . 2010 Honda Fit Sport 2012 Honda Fit Sport ( US ) For 2012 , the Fit
features revised floor , front fenders , A-pillars , and front corner - window glass . The Fit Sport features a revised grille , dark `` machined surface ''
finish alloy wheels , a black monochrome theme interior with chrome accents .
</item 16>

<item 17>
Honda Fit
Japan JDM - spec Honda Fit . Two engines ( 1.3 i - DSI and 1.5 VTEC ) were offered , each with a number of trim lines ranging from the basic `` Y '' to the
sporty `` S '' . The 1.3 L i - DSI was available with only the regular CVT automatic . The 1.5 L VTEC model with the CVT - 7 was added in September 2002 . A
five - speed manual was added in June 2004 for FWD model with the larger engine . Unique to the Japanese market , the Fit is also available in 4WD . Starting at
a price of about JPY1 , 123,000 is the basic 1.3 Y model . At the top of the range is the 1.5 W four - wheel - drive version for JPY1 , 743,000 . A bewildering
range of options and accessories are available at most levels , including Honda 's HDD GPS Navigation System called Internavi with its 6.5 - inch ( 170 mm )
colour screen . This system incorporates TV and FM radio .
</item 17>

<item 18>
Honda Fit
Made in China ) Drivetrain and platform ( edit ) Depending on the region , the Fit is available with a 1.2 - , 1.3 - ( in Europe referred as 1.4 L model ) , 1.5
- litre i - DSI engine , or 1.5 - litre VTEC engine . All four engines are based on Honda 's L - series engine family . The eight - valve i - DSI ( intelligent
dual and sequential ) engines use two spark plugs per cylinder , allowing petrol to burn more completely ; therefore , fuel consumption and emissions are
reduced while maximum torque at mid-range rpm is maintained . The 1.5 L VTEC engine has the typical 16 - valve configuration that can maximise output at high
rpm . Iinterior Honda Fit 's L - series of engines also provides the castings and reciprocating mass for Honda Marine 's 75 and 90 horsepower ( 67 kW ) outboard
motors , the BF75 and the BF90 .
</item 18>

<item 19>
Honda Fit
Energy consumption is 29 kW h per 100 miles , and the fuel economy rating for city driving is 132 MPGe ( 1.8 L / 100 km ) and 105 MPGe ( 2.2 L / 100 km ) for
highway . Under the Japanese JC08 test , the Fit EV achieved the current best AC energy consumption rate of 106 Wh / km and a range of 225 km ( 140 mi ) . The
Fit EV employs Toshiba 's SCiB batteries that can be recharged to 80 % capacity in 15 minutes and can be recharged up to 4,000 times , more than 2.5 times that
of other Li - ion batteries . The battery cells use lithium titanate oxide in the anode , providing rapid charge times and extending battery life . It also
provides stable discharge from extremely cold ( - 30 ° C ) to high temperature above 40 ° C. According to Honda , the SCiB battery can charge in about half the
time of a typical Li - ion battery . The Honda Fit EV , like the Honda CR - Z hybrid , will have three distinct driving modes : econ , normal , and sport .
</item 19>

<item 20>
Honda Fit
3 L L13A I4 ( petrol ) 1.5 L L15A I4 ( petrol ) Transmission 5 - speed manual 6 - speed manual 5 - speed automatic CVT automatic ( Japan ) Dimensions Wheelbase
2,500 mm ( 98.4 in ) Length 3,985 mm ( 156.9 in ) ( 2009 -- 11 ) 4,100 mm ( 161.4 in ) ( 2012 -- 13 ) 4,410 mm ( 173.6 in ) ( Fit Shuttle ) Width 1,695 mm (
66.7 in ) Height 1,525 mm ( 60.0 in ) 1,540 mm ( 60.6 in ) ( Fit Shuttle ) Curb weight 1,070 kg ( 2,359 lb ) The second generation Fit debuted on 17 October
2007 at the Tokyo Motor Show . At its introduction in 2007 , it won the Car of the Year Japan Award for the second time . The vehicle offered a longer wheelbase
than its predecessor and is wider and longer overall . Overall height is unchanged , while interior height increased by . 3 in .
</item 20>
=== END ITEM id=4661a50776014368 ===

=== ITEM id=7499855cd55b4407 ===
Gold sentences and facts:
Sentence 0: John Brown 's raid on Harper 's Ferry ( also known as John Brown 's raid or The raid on Harper 's Ferry ) was an effort by armed abolitionist John Brown to initiate an armed slave revolt in 1859 by taking over a United States arsenal at Harpers Ferry , Virginia . Brown 's party of 22 was defeated by a company of U.S. Marines , led by First Lieutenant Israel Greene . Colonel Robert E. Lee was in overall command of the operation to retake the arsenal . John Brown had originally asked Harriet Tubman and Frederick Douglass , both of whom he had met in his transformative years as an abolitionist in Springfield , Massachusetts , to join him in his raid , but Tubman was prevented by illness and Douglass declined , as he believed Brown 's plan would fail .
  Fact 0.0: John Brown's raid on Harper's Ferry is also known as John Brown's raid.
  Fact 0.1: John Brown's raid on Harper's Ferry is also known as The raid on Harper's Ferry.
  Fact 0.2: John Brown's raid on Harper's Ferry was an effort by armed abolitionist John Brown to initiate an armed slave revolt in 1859.
  Fact 0.3: The raid aimed to start the armed slave revolt by taking over a United States arsenal at Harpers Ferry, Virginia.
  Fact 0.4: Brown's party of 22 was defeated by a company of U.S. Marines.
  Fact 0.5: The company of U.S. Marines that defeated Brown's party was led by First Lieutenant Israel Greene.
  Fact 0.6: Colonel Robert E. Lee was in overall command of the operation to retake the arsenal.
  Fact 0.7: John Brown had originally asked Harriet Tubman to join him in the raid.
  Fact 0.8: John Brown had originally asked Frederick Douglass to join him in the raid.
  Fact 0.9: John Brown had met Harriet Tubman and Frederick Douglass during his transformative years as an abolitionist in Springfield, Massachusetts.
  Fact 0.10: Harriet Tubman was prevented from joining the raid by illness.
  Fact 0.11: Frederick Douglass declined to join the raid.
  Fact 0.12: Frederick Douglass believed Brown's plan would fail.
Sentence 1: By 3 : 30 that afternoon , President James Buchanan ordered a company of U.S. Marines ( the only government troops in the immediate area ) to march on Harpers Ferry under the command of Brevet Colonel Robert E. Lee , lieutenant colonel of the 2nd U.S. Cavalry Regiment. Lee had been on leave from his regiment , stationed in Texas , when he was hastily called to lead the detachment and had to command it while wearing his civilian clothes .
  Fact 1.0: By 3:30 that afternoon, President James Buchanan ordered a company of U.S. Marines to march on Harpers Ferry.
  Fact 1.1: The Marines were the only government troops in the immediate area.
  Fact 1.2: The Marines marched on Harpers Ferry under the command of Brevet Colonel Robert E. Lee.
  Fact 1.3: Robert E. Lee was lieutenant colonel of the 2nd U.S. Cavalry Regiment.
  Fact 1.4: Lee had been on leave from his regiment when he was hastily called to lead the detachment.
  Fact 1.5: Lee's regiment was stationed in Texas.
  Fact 1.6: Lee had to command the detachment while wearing his civilian clothes.

Retrieved items:
<item 1>
John Brown's raid on Harpers Ferry
The Kennedy Farmhouse served as `` barracks , arsenal , supply depot , mess hall , debate club , and home '' . It was very crowded and life there was tedious .
Brown was worried about arousing neighbors ' suspicions . As a result , the raiders had to stay indoors during the daytime , without much to do but study ,
drill , argue politics , discuss religion , and play cards and checkers . Brown 's daughter - in - law Martha served as cook and housekeeper . His daughter
Annie served as lookout . Brown wanted women at the farm , to prevent suspicions of a large all - male group . The raiders went outside at night to drill and
get fresh air . Thunderstorms were welcome since they concealed noise from Brown 's neighbors . Brown did not plan to have a sudden raid and escape to the
mountains . Rather , he intended to use those rifles and pikes he captured at the arsenal , in addition to those he brought along , to arm rebellious slaves
with the aim of striking terror in the slaveholders in Virginia . He believed that on the first night of action , 200 - 500 black slaves would join his line .
</item 1>

<item 2>
John Brown's raid on Harpers Ferry
p. 162 . ISBN 978 - 0195304510 . Jump up ^ Greeley , Horace ( 1864 ) . The American Conflict : A History : Part One . p. 292 . ISBN 9781417908288 . Jump up ^
National Park Service History Series . John Brown 's Raid ( 2009 ) , pp. 49 -- 50 Jump up ^ Emory M. Thomas , Robert E. Lee : A Biography ( 1995 ) pp. 180 Jump
up ^ Israel Green , Eyewitness Account , University of Virginia Jump up ^ Col. Robert E. Lee , Report to the Adjutant General Concerning the Attack at Harper 's
Ferry , University of Missouri Kansas City , Law School Jump up ^ Simmons , William J. , and Henry McNeal Turner . Men of Mark : Eminent , Progressive and
Rising . GM Rowell & Company , 1887 . p. 160 Jump up ^ Oates 1984 , p. 351 Jump up ^ Horowitz 2011 , p. 212 Jump up ^ James M. McPherson . Battle Cry of Freedom
.
</item 2>

<item 3>
John Brown's raid on Harpers Ferry
Regardless , one was killed trying to escape across the Potomac River , the other was wounded and later died in the Charles Town jail . ) 9 other civilians were
wounded . Marines Private Luke Quinn ( Killed during the storming of the engine house . ) Buried in Harpers Ferry Catholic Cemetery on Rte. 340 . Private
Matthew Ruppert ( Shot in the face during the storming of the engine house ; survived . ) Liberated slaves ( edit ) Mayor Beckham 's Will Book called for the
liberation of Isaac Gilbert , his wife , and three children upon his death . When Edwin Coppock killed Beckham the five slaves were free . See also ( edit )
List of incidents of civil unrest in the United States Notes ( edit ) Citations ( edit ) ^ Jump up to : `` John Brown 's raid on Harpers Ferry '' . History.com
. Retrieved 1 May 2015 . Jump up ^ In many books the town is called `` Harper 's Ferry . '' For example , `` Col.
</item 3>

<item 4>
John Brown's raid on Harpers Ferry
Contents ( hide ) 1 Brown 's preparation 2 Advance knowledge of raid 3 The raid 3.1 October 16 3.2 October 17 3.3 October 18 3.4 October 19 4 Aftermath 5
Casualties 5.1 John Brown 's raiders 5.2 Others 6 Liberated slaves 7 See also 8 Notes 8.1 Citations 8.2 Bibliography 9 External links Brown 's preparation (
edit ) John Brown rented the Kennedy Farmhouse , with a small cabin nearby , 4 miles ( 6.4 km ) north of Harpers Ferry near the community of Dargan in
Washington County , Maryland , and took up residence under the name Isaac Smith . Brown came with a small group of men minimally trained for military action .
His group included 18 men besides himself ( 13 white men , 5 black men ) . Northern abolitionist groups sent 198 breech - loading . 52 caliber Sharps carbines (
`` Beecher 's Bibles '' ) and 950 pikes ( obtained in late September from Charles Blair of Collinsville Axe Co.
</item 4>

<item 5>
John Brown's raid on Harpers Ferry
Captured John Brown ( also wounded ) Tried , convicted and executed by hanging December 2 , 1859 , in nearby Charles Town . Aaron Dwight Stevens ( shot and
captured October 18 . Hanged March 16 , 1860 in Charles Town . First buried at Eagleswood Mansion New Jersey ; reburied 1899 in a common grave near John Brown
at North Elba , New York . ) Edwin Coppock ( At age 24 , he shot and killed the mayor of Harpers Ferry , Fontaine Beckham , during the raid . He was later
executed at Charles Town on December 16 , 1859 and was buried in Salem , Ohio . ) John Anthony Copeland , Jr . ( A 25 - year - old free black , he joined the
raiders along with his uncle Lewis Leary . He was captured during the raid and executed on December 16 , 1859 , in Charles Town . The body was claimed by
Winchester Medical College as a teaching cadaver . The last resting place is unknown . Cenotaph memorial in Oberlin , Ohio . )
</item 5>

<item 6>
John Brown's raid on Harpers Ferry
2007 On Sunday night , October 16 , 1859 , Brown left four of his men behind as a rear - guard : his son , Owen Brown , Barclay Coppock , and Frank Meriam ; he
led the rest into the town of Harpers Ferry , Virginia . Brown detached a party under John Cook Jr. to capture Colonel Lewis Washington , great - grandnephew of
George Washington , at his nearby Beall - Air estate , some of his slaves , and two relics of George Washington : a sword allegedly presented to Washington by
Frederick the Great and two pistols given by Marquis de Lafayette , which Brown considered talismans . The party carried out its mission and returned via the
Allstadt House , where they took more hostages . Brown 's main party captured several watchmen and townspeople in Harpers Ferry . Brown 's men needed to capture
the weapons and escape before word could be sent to Washington . The raid was going well for Brown 's men . They cut the telegraph wire and seized a Baltimore &
Ohio train passing through . A free black man was the first casualty of the raid .
</item 6>

<item 7>
John Brown's raid on Harpers Ferry
, Collinsville , CT ) , in preparation for the raid . The United States Armory was a huge complex of buildings that manufactured small arms for the U.S. Army (
1801 -- 1861 ) , with an Arsenal ( storehouse ) that was thought to contain 100,000 muskets and rifles at the time . An illustration of Brown trying to persuade
abolitionist Frederick Douglass to join him in the raid on Harpers Ferry . Douglass refused . Brown attempted to attract more black recruits . He tried
recruiting Frederick Douglass as a liaison officer to the slaves in a meeting held in a quarry at Chambersburg , Pa . It was at this meeting that ex-slave ``
Emperor '' Shields Green consented to join with John Brown on his attack on the United States Armory , Green stating to Douglass `` I believe I will go with the
old man '' . Douglass declined , indicating to Brown that he believed the raid was a suicide mission . The plan was `` an attack on the federal government ''
that `` would array the whole country against us ... You will never get out alive '' , he warned .
</item 7>

<item 8>
John Brown's raid on Harpers Ferry
Charles Plummer Tidd ( Died during US Civil War . ) Osborne Perry Anderson ( Served as a soldier in Union Army , and wrote a memoir about the raid . Died 1870 )
Owen Brown ( Served as an officer in Union Army . Died January 8 , 1889 . Pasadena , California ( Brown 's Mountain ) ) Francis Jackson Meriam ( Served in the
army as a captain in the 3rd South Carolina Colored Infantry . ) Others ( edit ) Civilians Shepherd Heyward ( Free African - American B&O baggage master ;
killed . Buried in African - American Cemetery on Rt. 11 in Winchester , Va. , grave is unmarked ) Thomas Boerly ( Townsperson ; killed . ) George W. Turner (
Townsperson ; killed . ) Fontaine Beckham ( Town mayor ; killed . ) A slave belonging to Col. Washington was killed . A slave belonging to hostage John Allstad
was killed . ( Some claim the two slaves voluntarily joined Brown 's raiders , others say Brown forced them to fight .
</item 8>

<item 9>
John Brown's raid on Harpers Ferry
John Brown 's raid on Harpers Ferry - wikipedia John Brown 's raid on Harpers Ferry Jump to : navigation , search John Brown 's Raid on Harper 's Ferry Part of
pre-Civil War conflicts Harper 's Weekly illustration of U.S. Marines attacking John Brown 's `` Fort '' Date October 16 -- 18 , 1859 Location Harpers Ferry , (
West ) Virginia Result U.S. victory Belligerents United States Abolitionist Insurgents Commanders and leaders Robert E. Lee Israel Greene Jeb Stuart John Brown
Strength 88 U.S. Marines Unknown number of Virginia Militia and Maryland Militia 8 white men 12 free black men 1 freed slave 1 fugitive slave Casualties and
losses U.S.
</item 9>

<item 10>
John Brown's raid on Harpers Ferry
Greene later recounted what events occurred next : Quicker than thought I brought my saber down with all my strength upon ( Brown 's ) head . He was moving as
the blow fell , and I suppose I did not strike him where I intended , for he received a deep saber cut in the back of the neck . He fell senseless on his side ,
then rolled over on his back . He had in his hand a short Sharpe 's cavalry carbine . I think he had just fired as I reached Colonel Washington , for the Marine
who followed me into the aperture made by the ladder received a bullet in the abdomen , from which he died in a few minutes . The shot might have been fired by
someone else in the insurgent party , but I think it was from Brown . Instinctively as Brown fell I gave him a saber thrust in the left breast . The sword I
carried was a light uniform weapon , and , either not having a point or striking something hard in Brown 's accouterments , did not penetrate . The blade bent
double . In three minutes , all of the raiders still alive were taken prisoner and the action was over .
</item 10>

<item 11>
John Brown's raid on Harpers Ferry
The militia forced the raiders inside the engine house . They broke into the guardroom and freed over two dozen prisoners . Eight militiamen were wounded .
Alburtis said that he could have ended the raid with help from other citizens . By 3 : 30 that afternoon , President James Buchanan ordered a company of U.S.
Marines ( the only government troops in the immediate area ) to march on Harpers Ferry under the command of Brevet Colonel Robert E. Lee , lieutenant colonel of
the 2nd U.S. Cavalry Regiment. Lee had been on leave from his regiment , stationed in Texas , when he was hastily called to lead the detachment and had to
command it while wearing his civilian clothes . October 18 ( edit ) This section needs additional citations for verification . Please help improve this article
by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2017 ) ( Learn how and when to remove this template
message ) Lee first offered the role of attacking the engine house to the local militia units on the spot . Both militia commanders declined , and Lee turned to
the Marines .
</item 11>

<item 12>
John Brown's raid on Harpers Ferry
For example , `` Col. Robert E. Lee 's Report Concerning the Attack at Harper 's Ferry , October 19 , 1859 , '' ; Horace Greeley , The American Conflict : A
History of the Great Rebellion in the United States of America , 1860 -- 64 . Volume : 1 . ( 1866 ) , p. 279 ; French Ensor Chadwick , Causes of the Civil War ,
1859 -- 1861 ( 1906 ) p. 74 ; Allan Nevins , The Emergence of Lincoln ( 1950 ) vol 2 ch 3 ; James M. McPherson , Battle Cry of Freedom : The Civil War Era (
1988 ) , p. 201 ; Stephen W. Sears , Landscape Turned Red : The Battle of Antietam ( 2003 ) p. 116 . Jump up ^ Hoffman , Colonel Jon T. , USMC : A Complete
History , Marine Corps Association , Quantico , Virginia , ( 2002 ) , p. 84 . Jump up ^ Taylor , Marian ( 2004 ) .
</item 12>

<item 13>
John Brown's raid on Harpers Ferry
In his last speech , at his trial , he said to the court : ' ... had I so interfered in behalf of the rich , the powerful , the intelligent , the so - called
great , or in behalf of any of their friends , either father , mother , brother , sister , wife , or children , or any of that class , and suffered and
sacrificed what I have in this interference , it would have been all right ; and every man in this court would have deemed it an act worthy of reward rather
than punishment . ' Southerners had a mixed attitude towards their slaves . Many southern whites lived in fear of a slave insurrection . Paradoxically , whites
claimed that slaves were well treated and content in bondage . After the raid southerners initially lived in fear of slave uprisings and invasion by armed
abolitionists . The South 's reaction entered the second phase at around the time of Brown 's execution . Southerners were relieved that no slaves had
volunteered to help Brown . Southerners felt vindicated in their claims that slaves were content .
</item 13>

<item 14>
John Brown's raid on Harpers Ferry
Marines : 1 killed 1 wounded Virginia and Maryland Militia : Unknown 10 killed 7 captured 5 escaped Civilians : 6 killed 9 wounded John Brown 's raid on Harper
's Ferry ( also known as John Brown 's raid or The raid on Harper 's Ferry ) was an effort by armed abolitionist John Brown to initiate an armed slave revolt in
1859 by taking over a United States arsenal at Harpers Ferry , Virginia . Brown 's party of 22 was defeated by a company of U.S. Marines , led by First
Lieutenant Israel Greene . Colonel Robert E. Lee was in overall command of the operation to retake the arsenal . John Brown had originally asked Harriet Tubman
and Frederick Douglass , both of whom he had met in his transformative years as an abolitionist in Springfield , Massachusetts , to join him in his raid , but
Tubman was prevented by illness and Douglass declined , as he believed Brown 's plan would fail .
</item 14>

<item 15>
John Brown's raid on Harpers Ferry
A free black man was the first casualty of the raid . Hayward Shepherd , an African - American baggage handler on the train , confronted the raiders ; they shot
and killed him . For some reason , Brown let the train continue , and the conductor alerted the authorities down the line . Brown had been sure that he would
win the support of local slaves in joining the rebellion , but a massive uprising did not occur , because word had not been spread about the uprising , so the
slaves nearby did not know about it . Although the white townspeople soon began to fight back against the raiders , Brown 's men succeeded in capturing the
armory that evening . October 17 ( edit ) Army workers discovered Brown 's men early on the morning of October 17 . Local militia , farmers and shopkeepers
surrounded the armory . When a company of militia captured the bridge across the Potomac River , any route of escape for the raiders was cut off . During the
day , four townspeople were killed , including the mayor .
</item 15>

<item 16>
John Brown's raid on Harpers Ferry
online National Park Service History Series . John Brown 's Raid , Virginia Beach , VA : The Dunning Company Publishers ( 2009 ) Nevins , Allan . The Emergence
of Lincoln : Prelude to Civil War , 1859 -- 1861 ( 1950 ) , vol 4 of The Ordeal of the Union , esp ch 3 pp 70 -- 97 Oates , Stephen B. To Purge this Land with
Blood : A Biography of John Brown ( 1984 ) . Amherst , MA : The University of Massachusetts Press . Potter , David M. The Impending Crisis : 1848 -- 1861 ( 1976
) pp 356 -- 84 ; Pulitzer Prize winning history Reynolds , David S. John Brown , Abolitionist : The Man Who Killed Slavery , Sparked the Civil War , and Seeded
Civil Rights ( 2006 ) Villard , Oswald Garrison . John Brown , 1800 -- 1859 : A Biography Fifty Years After ( 1910 ) 738 pages , full text online Thomas , Emory
M. Robert E. Lee : A Biography ( 1995 ) .
</item 16>

<item 17>
John Brown's raid on Harpers Ferry
John Brown 's Raid on Harpers Ferry : A Brief History with Documents ( 2008 ) excerpt and text search Field , Ron . Avenging Angel ; John Brown 's Raid on
Harpers Ferry 1859 ( 2012 ) . Osprey Raid Series # 36 . Osprey Publishing . ISBN 9781849087575 Fraser , George MacDonald . Flashman and the Angel of the Lord (
1994 ) Lee , Robert E. `` Col. Robert E. Lee 's Report Concerning the Attack at Harper 's Ferry , October 19 , 1859 '' online Horwitz , Tony . Midnight Rising :
John Brown and the Raid That Sparked the Civil War ( 2011 ) Henry Holt and Company Mason , J.M. `` Senate Select Committee Report on the Harper 's Ferry
Invasion , June 15 , 1860 '' online Nalty , Bernard C. The United States Marines at Harpers Ferry and in the Civil War ( 1959 ) History & Museums Division ,
United States Marine Corps . online National Park Service History Series .
</item 17>

<item 18>
John Brown's raid on Harpers Ferry
During the day , four townspeople were killed , including the mayor . Realizing his escape was cut , Brown took nine of his captives and moved into the smaller
engine house , which would come to be known as John Brown 's Fort . The raiders blocked entry of the windows and doors and traded sporadic gunfire with
surrounding forces . At one point Brown sent out his son , Watson , and Aaron Dwight Stevens with a white flag , but Watson was mortally wounded and Stevens was
shot and captured . The raid was rapidly failing . One of Brown 's men , William H. Leeman , panicked and made an attempt to flee by swimming across the Potomac
River , but he was shot and fatally injured while doing so . During the intermittent shooting , Brown 's other son , Oliver , was also hit ; he died after a
brief period . At around 3 : 00 p.m. a militia company led by Captain E.G. Alburtis arrived by train from Martinsburg , Virginia . Most of the militia members
were Baltimore & Ohio Railroad employees . The militia forced the raiders inside the engine house .
</item 18>

<item 19>
John Brown's raid on Harpers Ferry
84 . Jump up ^ Taylor , Marian ( 2004 ) . Harriet Tubman : Antislavery Activist ( New ed . ) . Chelsea House Publishers . pp. 68 -- 69 . ISBN 978 - 0 - 7910 -
8340 - 6 . Jump up ^ `` The Kennedy Farmhouse '' , John Brown website Jump up ^ `` The Harpers Ferry Raid '' . pbs.org . Retrieved 2014 - 12 - 09 . Jump up ^
James M. McPherson , Battle Cry of Freedom : The Civil War Era ( 2003 ) p. 205 Jump up ^ National Park Service History Series . John Brown 's Raid ( 2009 ) ,
pp. 22 -- 30 . Jump up ^ Allan Nevins , The Emergence of Lincoln : Prelude to Civil War , 1859 -- 1861 ( 1950 ) , vol. 4 , pp. 72 -- 73 Jump up ^ National Park
Service History Series . John Brown 's Raid ( 2009 ) , p.
</item 19>

<item 20>
John Brown's raid on Harpers Ferry
October 19 ( edit ) Robert E. Lee made a synopsis of the events that took place at Harpers Ferry . According to Lee 's notes , Lee believed John Brown was a
madman , `` ... the plan ( raiding the Harpers Ferry Arsenal ) was the attempt of a fanatic or madman . '' Lee also believed that the blacks in the raid were
forced by Brown . `` The blacks , whom he ( John Brown ) forced from their homes in this neighborhood , as far as I could learn , gave him no voluntary
assistance . '' Lee attributed John Brown 's `` temporary success '' by creating panic and confusion and by `` magnifying '' the number of participants involved
in the raid . Aftermath ( edit ) See also : Virginia v. John Brown A contemporary newspaper illustration showing the interior of the engine house immediately
before the door is broken down by U.S. Marines John Brown wrote his last prophecy on December 2 of 1859 . Colonel Lee and John Stuart searched the surrounding
country for fugitives who had participated in the attack .
</item 20>
=== END ITEM id=7499855cd55b4407 ===
