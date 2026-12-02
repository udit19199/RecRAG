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

=== ITEM id=54c8f2b500f2a925 ===
Gold sentences and facts:
Sentence 0: 12 -- Bart Cummings ( 1965 , 1966 , 1967 , 1974 , 1975 , 1977 , 1979 , 1990 , 1991 , 1996 , 1999 , 2008 )
  Fact 0.0: Bart Cummings has 12 Melbourne Cup wins.
  Fact 0.1: Bart Cummings won the Melbourne Cup in 1965.
  Fact 0.2: Bart Cummings won the Melbourne Cup in 1966.
  Fact 0.3: Bart Cummings won the Melbourne Cup in 1967.
  Fact 0.4: Bart Cummings won the Melbourne Cup in 1974.
  Fact 0.5: Bart Cummings won the Melbourne Cup in 1975.
  Fact 0.6: Bart Cummings won the Melbourne Cup in 1977.
  Fact 0.7: Bart Cummings won the Melbourne Cup in 1979.
  Fact 0.8: Bart Cummings won the Melbourne Cup in 1990.
  Fact 0.9: Bart Cummings won the Melbourne Cup in 1991.
  Fact 0.10: Bart Cummings won the Melbourne Cup in 1996.
  Fact 0.11: Bart Cummings won the Melbourne Cup in 1999.
  Fact 0.12: Bart Cummings won the Melbourne Cup in 2008.
Sentence 1: 12 -- Bart Cummings ( 1965 , 1966 , 1967 , 1974 , 1975 , 1977 , 1979 , 1990 , 1991 , 1996 , 1999 , 2008 ) 5 -- Etienne de Mestre ( 1861 , 1862 , 1867 , 1877 , 1878 ) 5 -- Lee Freedman ( 1989 , 1992 , 1995 , 2004 , 2005 )
  Fact 1.0: Bart Cummings has 12 Melbourne Cup wins.
  Fact 1.1: Bart Cummings won the Melbourne Cup in 1965.
  Fact 1.2: Bart Cummings won the Melbourne Cup in 1966.
  Fact 1.3: Bart Cummings won the Melbourne Cup in 1967.
  Fact 1.4: Bart Cummings won the Melbourne Cup in 1974.
  Fact 1.5: Bart Cummings won the Melbourne Cup in 1975.
  Fact 1.6: Bart Cummings won the Melbourne Cup in 1977.
  Fact 1.7: Bart Cummings won the Melbourne Cup in 1979.
  Fact 1.8: Bart Cummings won the Melbourne Cup in 1990.
  Fact 1.9: Bart Cummings won the Melbourne Cup in 1991.
  Fact 1.10: Bart Cummings won the Melbourne Cup in 1996.
  Fact 1.11: Bart Cummings won the Melbourne Cup in 1999.
  Fact 1.12: Bart Cummings won the Melbourne Cup in 2008.
  Fact 1.13: Etienne de Mestre has 5 Melbourne Cup wins.
  Fact 1.14: Etienne de Mestre won the Melbourne Cup in 1861.
  Fact 1.15: Etienne de Mestre won the Melbourne Cup in 1862.
  Fact 1.16: Etienne de Mestre won the Melbourne Cup in 1867.
  Fact 1.17: Etienne de Mestre won the Melbourne Cup in 1877.
  Fact 1.18: Etienne de Mestre won the Melbourne Cup in 1878.
  Fact 1.19: Lee Freedman has 5 Melbourne Cup wins.
  Fact 1.20: Lee Freedman won the Melbourne Cup in 1989.
  Fact 1.21: Lee Freedman won the Melbourne Cup in 1992.
  Fact 1.22: Lee Freedman won the Melbourne Cup in 1995.
  Fact 1.23: Lee Freedman won the Melbourne Cup in 2004.
  Fact 1.24: Lee Freedman won the Melbourne Cup in 2005.
Sentence 2: 1877 is also the year that the trainer Etienne de Mestre won his fourth Melbourne Cup with Chester owned by Hon . James White . In 1878 , as in previous years De Mestre fielded more than one horse . He entered the favourite Firebell ( owned by W.S. Cox ) who finished last , Chester ( owned by Hon . James White ) the previous year 's winner who fell , and Calamia ( owned by de Mestre ) who , though less fancied , won easily by two lengths . First prize was £ 1,790 , the crowd was 80,000 and there were 30 starters . De Mestre 's 1878 win with Calamia brought to 5 the number of Melbourne Cups he had won . This record was not to be matched for nearly 100 years when the trainer Bart Cummings won his fifth Melbourne Cup in 1975 . Bart Cummings , regarded as the best Australian horse trainer of all time , went on to win 12 Melbourne Cups to 2008 .
  Fact 2.0: In 1877, the trainer Etienne de Mestre won his fourth Melbourne Cup.
  Fact 2.1: In 1877, Etienne de Mestre won with Chester.
  Fact 2.2: Chester was owned by Hon. James White.
  Fact 2.3: In 1878, as in previous years, Etienne de Mestre fielded more than one horse.
  Fact 2.4: Etienne de Mestre entered the favourite Firebell in 1878.
  Fact 2.5: Firebell was owned by W.S. Cox.
  Fact 2.6: Firebell finished last in 1878.
  Fact 2.7: Etienne de Mestre entered Chester in 1878.
  Fact 2.8: Chester was owned by Hon. James White.
  Fact 2.9: Chester was the previous year's winner.
  Fact 2.10: Chester fell in 1878.
  Fact 2.11: Etienne de Mestre entered Calamia in 1878.
  Fact 2.12: Calamia was owned by Etienne de Mestre.
  Fact 2.13: Calamia was less fancied.
  Fact 2.14: Calamia won easily by two lengths in 1878.
  Fact 2.15: First prize in 1878 was £1,790.
  Fact 2.16: The crowd in 1878 was 80,000.
  Fact 2.17: There were 30 starters in 1878.
  Fact 2.18: De Mestre's 1878 win with Calamia brought to 5 the number of Melbourne Cups he had won.
  Fact 2.19: De Mestre's record of 5 Melbourne Cups was not matched for nearly 100 years.
  Fact 2.20: Bart Cummings won his fifth Melbourne Cup in 1975.
  Fact 2.21: Bart Cummings is regarded as the best Australian horse trainer of all time.
  Fact 2.22: Bart Cummings went on to win 12 Melbourne Cups, up to 2008.

Retrieved items:
<item 1>
Melbourne Cup
1 Melbourne Cup Tour 3 History 3.1 Early years 3.2 Recent years 3.3 Timeline of notable events 3.4 Public holiday 4 Results and records 4.1 Most wins by a horse
4.2 Most wins by a jockey 4.3 Most wins by a trainer 4.4 Most wins by an owner 4.5 Other records 5 Attendance 6 Off the track 7 See also 8 Notes 9 Further
reading 10 External links Qualifying and race conditions ( edit ) 1932 & 1934 winner Peter Pan ridden by jockey Darby Munro , won twice The race is a quality
handicap for horses 3 years old and over , run over a distance of 3,200 metres , on the first Tuesday in November at Flemington Racecourse . The minimum
handicap weight is 50 kg . There is no maximum weight , but the top allocated weight must not be less than 57 kg . The weight allocated to each horse is
declared by the VRC Handicapper in early September .
</item 1>

<item 2>
Melbourne Cup
Perhaps they should have kept their money , however . The outsider Briseis comfortably won by 1 length in the biggest field of all time , and in an extremely
good time , so it is unlikely that the horses who perished could have beaten her . 1877 is also the year that the trainer Etienne de Mestre won his fourth
Melbourne Cup with Chester owned by Hon . James White . In 1878 , as in previous years De Mestre fielded more than one horse . He entered the favourite Firebell
( owned by W.S. Cox ) who finished last , Chester ( owned by Hon . James White ) the previous year 's winner who fell , and Calamia ( owned by de Mestre ) who ,
though less fancied , won easily by two lengths . First prize was £ 1,790 , the crowd was 80,000 and there were 30 starters . De Mestre 's 1878 win with Calamia
brought to 5 the number of Melbourne Cups he had won . This record was not to be matched for nearly 100 years when the trainer Bart Cummings won his fifth
Melbourne Cup in 1975 .
</item 2>

<item 3>
Melbourne Cup
Both horses had been stabled in Japan . Corowa , NSW trained `` Leica Falcon '' also was not be permitted to race in Victoria , despite Corowa being close to
the Victorian border . Leica Falcon was ordained as the new staying star of Australian racing in 2005 when he ran fourth in both the Caulfield Cup and in Makybe
Diva 's famous third Melbourne Cup victory . But serious leg injuries saw the horse not race for another 20 months . Efficient , the previous year 's VRC Derby
winner , won the race . In 2013 , Damien Oliver returned from an eight - month ban , after betting against his own mount at a previous race meet , to win his
3rd Melbourne cup . 180 degree panorama of the racecourse Timeline of Notable events ( edit ) 1861 - The very first Melbourne Cup was held with 17 runners . The
eventful race ( a horse bolted prior to the start and 3 horses fell during the race of which 2 had to be put down ) was won by Archer . 1862 - Archer became the
first horse to win the race twice .
</item 3>

<item 4>
Melbourne Cup
He carried 53 lb ( 24 kg ) more than second placed horse Highborn . 1894 -- Strand starts were introduced to Flemington . 1896 -- The Melbourne Cup was first
filmed . This race was won by Newhaven . 1915 -- First woman owner to win was Mrs E.A. Widdis with Patrobas . 1916 -- The race was postponed until the following
Saturday . 1925 -- The first radio broadcast of the Melbourne Cup was made by the Australian Broadcasting Company . 1930 - The legendary Phar Lap won his
Melbourne Cup ( after a 3rd placing the previous year ) , as the shortest priced favourite in history and the only favourite to win at ' odds on ' ( 8 / 11 ) .
1931 -- The first year the totalisator operated at the Melbourne Cup . The Totalisator Agency Board was introduced in 1961 . It was also the last of 3 Melbourne
Cups that Phar Lap contested , where the handicappers allotted him 10 st 10 lb ( 68 kg ) , the heaviest weight ever carried in the race . He only managed to
finish 8th behind White Nose .
</item 4>

<item 5>
Melbourne Cup
Subsequent foreign bred horses to win Cup were Backwood 1924 ; Phar Lap 1930 ; Wotan 1936 Belldale Ball 1980 ; At Talaq 1986 ; Kingston Rule 1990 ; Vintage Crop
1993 ; Jeune 1994 ; Media Puzzle 2002 ; Makybe Diva 2003 , 2004 , 2005 ; Americain 2010 and Dunaden 2011 . The 1938 Melbourne Cup was won by trainer Mrs. Allan
McDonald , who conditioned Catalogue . Mrs McDonald was a successful trainer in New Zealand , however , at the time women were not allowed to compete as
trainers in Australia so her husband 's name was officially recorded as the winning trainer . The 2001 edition was won by New Zealand mare Ethereal , trained by
Sheila Laxon , the first woman to formally train a Melbourne Cup winner . She also won the Caulfield Cup , a 2,400 metre race also held in Melbourne , and
therefore has won the `` Cups Double '' .
</item 5>

<item 6>
Melbourne Cup
The first jockey of Indigenous heritage to ride a Melbourne Cup winner was Frank Reys in 1973 on Gala Supreme , who had a Filipino father and a half -
Aboriginal mother . Recent years ( edit ) Wikinews has related news : Delta Blues wins 2006 Melbourne Cup Makybe Diva wins the Melbourne Cup Efficient wins
Melbourne Cup Viewed wins the 2008 Melbourne Cup The race has undergone several alterations in recent years , the most visible being the entry of many foreign -
trained horses . Most have failed to cope with the conditions ; the three successful `` foreign raids '' include two by Irish trainer Dermot K. Weld successful
in 1993 and 2002 , and one in 2006 by Katsumi Yoshida of Japan 's renowned Yoshida racing and breeding family . The attraction for foreigners to compete was ,
primarily , the low - profile change to the new `` quality handicap '' weighting system . The 1910 Melbourne Cup was won by Comedy King , the first foreign bred
horse to do so .
</item 6>

<item 7>
Melbourne Cup
Bart Cummings , regarded as the best Australian horse trainer of all time , went on to win 12 Melbourne Cups to 2008 . Martini - Henry , the 1883 Melbourne Cup
winner In 1883 , the hardy New Zealand bred , Martini - Henry won the VRC Derby , the Melbourne Cup and on the following Monday retained his undefeated record
by winning Mares ' Produce Stakes . Phar Lap winning the Melbourne Cup Race from Second Wind and Shadow King on 5 November 1930 . Phar Lap , the most famous
horse in the world of his day , won the 1930 Melbourne Cup at 11 / 8 odds on , the shortest priced favourite in the history of the race . He had to be hidden
away at Geelong before the race after an attempt was made to shoot him and only emerged an hour before the race time of the Cup . Phar Lap also competed in 1929
and 1931 , but came 3rd and 8th respectively , despite heavy favouritism in both years . There are a few legends of the first Aboriginal jockey to ride a
Melbourne Cup .
</item 7>

<item 8>
Melbourne Cup
Maree Lyndon became the first female to ride in the Melbourne Cup , when she partnered Argonaut Style in 1987 , in which she ran second last in the 21 horse
field . In 2004 , Makybe Diva became the first mare to win two cups , and also the first horse to win with different trainers , after David Hall moved to Hong
Kong and transferred her to the Lee Freedman stables . The 2005 Melbourne Cup was held before a crowd of 106,479 . Makybe Diva made history by becoming the only
horse to win the race three times . Trainer Lee Freedman said after the race , `` Go and find the youngest child on the course , because that 's the only person
here who will have a chance of seeing this happen again in their lifetime . '' Due to the 2007 Australian Equine influenza outbreak , believed to have been
started by a horse brought into Australia from Japan , neither Delta Blues nor Pop Rock participated in the 2007 Melbourne Cup . Both horses had been stabled in
Japan .
</item 8>

<item 9>
Melbourne Cup
The race was won by the George Hanlon trained 40 - 1 outsider Piping Lane ridden by John Letts and carrying only 48 kg . 1985 -- The first sponsored Melbourne
Cup , and the first million dollar Cup , with $650,000 for the winner . 1987 -- First female jockey to ride in the cup was Maree Lyndon on Argonaut Style .
Dunaden : 2011 Melbourne Cup winner , painted by Charles Church 1993 -- The Dermot Weld trained Irish gelding Vintage Crop became the first Northern hemisphere
trained horse to win the Melbourne Cup and the first Irish horse . 2001 -- Sheila Laxon , was the first woman trainer to officially win the Melbourne Cup .
However , Mrs. A. McDonald ( 1938 ) with Catalogue was really the first woman trainer to win . Women then could not be registered as trainers in Australia , and
it was her husband who was the registered trainer . Mrs. McDonald 's win was as a female trainer of a female owned horse . 2003 -- First Australian female
jockey to ride in the cup was Clare Lindop on Debben .
</item 9>

<item 10>
Melbourne Cup
2003 -- The first Melbourne Cup Tour was conducted around Australia , and the biggest crowd , of 122,736 , is recorded at Flemington . 2005 -- Makybe Diva
became the only horse so far to win the Melbourne Cup three times . 2008 -- The `` Cup King '' , Bart Cummings , took his 12th win in the Melbourne Cup with
Viewed 2010 - 150th anniversary . Americain becomes the first French - trained horse to win the race , and Gerald Mosse the first French jockey . 2011 - French
based horse Dunaden wins from Red Cadeaux in the closest finish ever . 2012 - The first seven finishers in the race were bred in Ireland . 2013 - Trainer Gai
Waterhouse became the first Australian female trainer to train the winner of the race when Fiorente won . Her father , legendary trainer Tommy J. Smith was also
a Melbourne Cup Winning trainer ( Toparoa in 1955 and Just A Dash in 1981 ) . 2014 - Two horses die due to racing in the 2014 Melbourne Cup .
</item 10>
=== END ITEM id=54c8f2b500f2a925 ===

=== ITEM id=c6e5bc7eb1b841f9 ===
Gold sentences and facts:
Sentence 0: Late in the 20th century , lithium became an important component of battery electrolytes and electrodes , because of its high electrode potential . Because of its low atomic mass , it has a high charge - and power - to - weight ratio . A typical lithium - ion battery can generate approximately 3 volts per cell , compared with 2.1 volts for lead - acid or 1.5 volts for zinc - carbon cells . Lithium - ion batteries , which are rechargeable and have a high energy density , should not be confused with lithium batteries , which are disposable ( primary ) batteries with lithium or its compounds as the anode . Other rechargeable batteries that use lithium include the lithium - ion polymer battery , lithium iron phosphate battery , and the nanowire battery .
  Fact 0.0: Late in the 20th century, lithium became an important component of battery electrolytes.
  Fact 0.1: Late in the 20th century, lithium became an important component of battery electrodes.
  Fact 0.2: Lithium became an important battery component because of its high electrode potential.
  Fact 0.3: Lithium has a low atomic mass.
  Fact 0.4: Because of its low atomic mass, lithium has a high charge-to-weight ratio.
  Fact 0.5: Because of its low atomic mass, lithium has a high power-to-weight ratio.
  Fact 0.6: A typical lithium-ion battery can generate approximately 3 volts per cell.
  Fact 0.7: Lead-acid batteries generate 2.1 volts.
  Fact 0.8: Zinc-carbon cells generate 1.5 volts.
  Fact 0.9: Lithium-ion batteries are rechargeable.
  Fact 0.10: Lithium-ion batteries have a high energy density.
  Fact 0.11: Lithium-ion batteries should not be confused with lithium batteries.
  Fact 0.12: Lithium batteries are disposable (primary) batteries.
  Fact 0.13: Lithium batteries have lithium or its compounds as the anode.
  Fact 0.14: Other rechargeable batteries that use lithium include the lithium-ion polymer battery.
  Fact 0.15: Other rechargeable batteries that use lithium include the lithium iron phosphate battery.
  Fact 0.16: Other rechargeable batteries that use lithium include the nanowire battery.
Sentence 1: Lithium and its compounds have several industrial applications , including heat - resistant glass and ceramics , lithium grease lubricants , flux additives for iron , steel and aluminium production , lithium batteries , and lithium - ion batteries . These uses consume more than three quarters of lithium production .
  Fact 1.0: Lithium and its compounds have several industrial applications.
  Fact 1.1: Lithium and its compounds are used in heat-resistant glass and ceramics.
  Fact 1.2: Lithium and its compounds are used in lithium grease lubricants.
  Fact 1.3: Lithium and its compounds are used as flux additives for iron, steel and aluminium production.
  Fact 1.4: Lithium and its compounds are used in lithium batteries.
  Fact 1.5: Lithium and its compounds are used in lithium-ion batteries.
  Fact 1.6: These uses consume more than three quarters of lithium production.

Retrieved items:
<item 1>
Lithium
Evidence now appears to be sufficient to accept lithium as essential ; a provisional RDA of 1,000 μg / day is suggested for a 70 kg adult . Precautions ( edit )
NFPA 704 fire diamond Fire diamond hazard sign for lithium metal Lithium is corrosive and requires special handling to avoid skin contact . Breathing lithium
dust or lithium compounds ( which are often alkaline ) initially irritate the nose and throat , while higher exposure can cause a buildup of fluid in the lungs
, leading to pulmonary edema . The metal itself is a handling hazard because contact with moisture produces the caustic lithium hydroxide . Lithium is safely
stored in non-reactive compounds such as naphtha . Regulation ( edit ) Some jurisdictions limit the sale of lithium batteries , which are the most readily
available source of lithium for ordinary consumers . Lithium can be used to reduce pseudoephedrine and ephedrine to methamphetamine in the Birch reduction
method , which employs solutions of alkali metals dissolved in anhydrous ammonia .
</item 1>

<item 2>
Lithium
Another significant mineral of lithium is lepidolite . A newer source for lithium is hectorite clay , the only active development of which is through the
Western Lithium Corporation in the United States . At 20 mg lithium per kg of Earth 's crust , lithium is the 25th most abundant element . According to the
Handbook of Lithium and Natural Calcium , `` Lithium is a comparatively rare element , although it is found in many rocks and some brines , but always in very
low concentrations . There are a fairly large number of both lithium mineral and brine deposits but only comparatively few of them are of actual or potential
commercial value . Many are very small , others are too low in grade . '' The US Geological Survey estimates that in 2010 , Chile had the largest reserves by
far ( 7.5 million tonnes ) and the highest annual production ( 8,800 tonnes ) . One of the largest reserve bases of lithium is in the Salar de Uyuni area of
Bolivia , which has 5.4 million tonnes . Other major suppliers include Australia , Argentina and China .
</item 2>

<item 3>
Lithium
000,000 Portugal 200 60,000 N / A Russia - - 1,000,000 Serbia - - 1,000,000 United States 38,000 6,900,000 Zimbabwe 900 23,000 100,000 + World total 32,500
14,000,000 46,900,000 See also : Lithium minerals Although lithium is widely distributed on Earth , it does not naturally occur in elemental form due to its
high reactivity . The total lithium content of seawater is very large and is estimated as 230 billion tonnes , where the element exists at a relatively constant
concentration of 0.14 to 0.25 parts per million ( ppm ) , or 25 micromolar ; higher concentrations approaching 7 ppm are found near hydrothermal vents .
Estimates for the Earth 's crustal content range from 20 to 70 ppm by weight . In keeping with its name , lithium forms a minor part of igneous rocks , with the
largest concentrations in granites . Granitic pegmatites also provide the greatest abundance of lithium - containing minerals , with spodumene and petalite
being the most commercially viable sources .
</item 3>

<item 4>
Lithium is a reactive, widely distributed element found mainly in brines and minerals such as spodumene and petalite, not naturally in pure form. Major reserves
and production are concentrated in South America, Australia, and China; extraction commonly uses solar evaporation of brines. Discovered in 1817 and first
isolated in 1821, lithium now serves chiefly in batteries, glass and ceramics, lubricants, and metallurgy. It occurs in organisms only in trace amounts,
</item 4>

<item 5>
Lithium
2 10 cm / mol ( 298 K ) Young 's modulus 4.9 GPa Shear modulus 4.2 GPa Bulk modulus 11 GPa Mohs hardness 0.6 Brinell hardness 5 MPa CAS Number 7439 - 93 - 2
History Discovery Johan August Arfwedson ( 1817 ) First isolation William Thomas Brande ( 1821 ) Main isotopes of lithium Isotope Abundance Half - life ( t )
Decay mode Product Li 5 % stable Li 95 % stable Li content may be as low as 3.75 % in natural samples . Li would therefore have a content of up to 96.25 % .
view talk references in Wikidata Lithium ( from Greek : λίθος , translit . lithos , lit . ' stone ' ) is a chemical element with symbol Li and atomic number 3 .
It is a soft , silvery - white alkali metal . Under standard conditions , it is the lightest metal and the lightest solid element . Like all alkali metals ,
lithium is highly reactive and flammable , and is stored in mineral oil .
</item 5>

<item 6>
Lithium
Worldwide , this is one of the largest use for lithium compounds . Glazes containing lithium oxides are used for ovenware . Lithium carbonate ( Li CO ) is
generally used in this application because it converts to the oxide upon heating . Electrical and electronics ( edit ) Late in the 20th century , lithium became
an important component of battery electrolytes and electrodes , because of its high electrode potential . Because of its low atomic mass , it has a high charge
- and power - to - weight ratio . A typical lithium - ion battery can generate approximately 3 volts per cell , compared with 2.1 volts for lead - acid or 1.5
volts for zinc - carbon cells . Lithium - ion batteries , which are rechargeable and have a high energy density , should not be confused with lithium batteries
, which are disposable ( primary ) batteries with lithium or its compounds as the anode . Other rechargeable batteries that use lithium include the lithium -
ion polymer battery , lithium iron phosphate battery , and the nanowire battery . Lubricating greases ( edit ) Main article : Lithium grease The third most
common use of lithium is in greases .
</item 6>

<item 7>
Lithium (Li, atomic number 3) is a soft, silvery-white, highly reactive alkali metal—the lightest solid element—with one valence electron. Discovered in 1817,
it occurs naturally only in compounds, chiefly minerals and brines, and is extracted electrolytically. Its stable isotopes are lithium-6 and lithium-7. Uses
include batteries, alloys, ceramics, air purification, medicines, organic synthesis, and nuclear technology, including tritium production
</item 7>

<item 8>
Lithium
Lithium and its compounds have several industrial applications , including heat - resistant glass and ceramics , lithium grease lubricants , flux additives for
iron , steel and aluminium production , lithium batteries , and lithium - ion batteries . These uses consume more than three quarters of lithium production .
Lithium is present in biological systems in trace amounts ; its functions are uncertain . Lithium salts have proven to be useful as a mood - stabilizing drug in
the treatment of bipolar disorder in humans . Contents ( hide ) 1 Properties 1.1 Atomic and physical 1.2 Chemistry and compounds 1.3 Isotopes 2 Occurrence 2.1
Astronomical 2.2 Terrestrial 2.3 Biological 3 History 4 Production 4.1 Reserves 4.2 Pricing 4.3 Extraction 5 Uses 5.1 Ceramics and glass 5.2 Electrical and
electronics 5.3 Lubricating greases 5.4 Metallurgy 5.5 Silicon nano - welding 5.6 Other chemical and industrial uses 5.6. 1 Pyrotechnics 5.6. 2 Air purification
5.6.
</item 8>

<item 9>
Lithium
The stockpiled lithium was depleted in lithium - 6 by 75 % , which was enough to affect the measured atomic weight of lithium in many standardized chemicals ,
and even the atomic weight of lithium in some `` natural sources '' of lithium ion which had been `` contaminated '' by lithium salts discharged from isotope
separation facilities , which had found its way into ground water . Lithium was used to decrease the melting temperature of glass and to improve the melting
behavior of aluminium oxide when using the Hall - Héroult process . These two uses dominated the market until the middle of the 1990s . After the end of the
nuclear arms race , the demand for lithium decreased and the sale of Department of Energy stockpiles on the open market further reduced prices . In the mid
1990s , several companies started to extract lithium from brine which proved to be a less expensive than underground or open - pit mining . Most of the mines
closed or shifted their focus to other materials because only the ore from zoned pegmatites could be mined for a competitive price . For example , the US mines
near Kings Mountain , North Carolina closed before the beginning of the 21st century .
</item 9>

<item 10>
Lithium
When cut open , it exhibits a metallic luster , but moist air corrodes it quickly to a dull silvery gray , then black tarnish . It never occurs freely in nature
, but only in ( usually ionic ) compounds , such as pegmatitic minerals which were once the main source of lithium . Due to its solubility as an ion , it is
present in ocean water and is commonly obtained from brines . Lithium metal is isolated electrolytically from a mixture of lithium chloride and potassium
chloride . The nucleus of the lithium atom verges on instability , since the two stable lithium isotopes found in nature have among the lowest binding energies
per nucleon of all stable nuclides . Because of its relative nuclear instability , lithium is less common in the solar system than 25 of the first 32 chemical
elements even though its nuclei are very light : it is an exception to the trend that heavier nuclei are less common . For related reasons , lithium has
important uses in nuclear physics . The transmutation of lithium atoms to helium in 1932 was the first fully man - made nuclear reaction , and lithium deuteride
serves as a fusion fuel in staged thermonuclear weapons .
</item 10>

<item 11>
A broad bibliography traces lithium from its 1817 discovery and early chemistry through geology, brines and seawater extraction, reserves, mining, production,
pricing and supply constraints. It covers batteries, recycling and safety; alloys, ceramics, lubricants, medicine, nutrition, industrial and nuclear uses; and
research in chemistry, materials science, geology, astronomy and isotope physics. Sources include historical papers, scientific journals, books, USGS and
government reports, and news coverage, mostly from
</item 11>

<item 12>
Lithium
However , it was not until 1817 that Johan August Arfwedson , then working in the laboratory of the chemist Jöns Jakob Berzelius , detected the presence of a
new element while analyzing petalite ore . This element formed compounds similar to those of sodium and potassium , though its carbonate and hydroxide were less
soluble in water and more alkaline . Berzelius gave the alkaline material the name `` lithion / lithina '' , from the Greek word λιθoς ( transliterated as
lithos , meaning `` stone '' ) , to reflect its discovery in a solid mineral , as opposed to potassium , which had been discovered in plant ashes , and sodium ,
which was known partly for its high abundance in animal blood . He named the metal inside the material `` lithium '' . Arfwedson later showed that this same
element was present in the minerals spodumene and lepidolite . In 1818 , Christian Gmelin was the first to observe that lithium salts give a bright red color to
flame . However , both Arfwedson and Gmelin tried and failed to isolate the pure element from its salts .
</item 12>

<item 13>
Lithium
This use was supported by the fact that lithium - based soaps have a higher melting point than other alkali soaps , and are less corrosive than calcium based
soaps . The small demand for lithium soaps and lubricating greases was supported by several small mining operations , mostly in the US . The demand for lithium
increased dramatically during the Cold War with the production of nuclear fusion weapons . Both lithium - 6 and lithium - 7 produce tritium when irradiated by
neutrons , and are thus useful for the production of tritium by itself , as well as a form of solid fusion fuel used inside hydrogen bombs in the form of
lithium deuteride . The US became the prime producer of lithium between the late 1950s and the mid 1980s . At the end , the stockpile of lithium was roughly
42,000 tonnes of lithium hydroxide .
</item 13>

<item 14>
Lithium
We are not aware of any discoveries of lithium , ' he said . '' Lithia ( `` lithium brine '' ) is associated with tin mining areas in Cornwall , England and an
evaluation project from 400 - metre deep test boreholes is under consideration . If successful the hot brines will also provide geothermal energy to power the
lithium extraction and refining process . Biological ( edit ) Lithium is found in trace amount in numerous plants , plankton , and invertebrates , at
concentrations of 69 to 5,760 parts per billion ( ppb ) . In vertebrates the concentration is slightly lower , and nearly all vertebrate tissue and body fluids
contain lithium ranging from 21 to 763 ppb . Marine organisms tend to bioaccumulate lithium more than terrestrial organisms . Whether lithium has a
physiological role in any of these organisms is unknown . History ( edit ) Johan August Arfwedson is credited with the discovery of lithium in 1817 Petalite (
LiAlSi O ) was discovered in 1800 by the Brazilian chemist and statesman José Bonifácio de Andrada e Silva in a mine on the island of Utö , Sweden .
</item 14>

<item 15>
Lithium
Each batch takes from 18 to 24 months . In 1998 , the price of lithium was about 95 USD / kg ( or 43 USD / lb ) . Reserves ( edit ) Worldwide identified
reserves in 2008 were estimated by the US Geological Survey ( USGS ) to be 13 million tonnes , though an accurate estimate of world lithium reserves is
difficult . One reason for this is that most lithium classification schemes are developed for solid ore deposits , whereas brine is a fluid that is problematic
to treat with the same classification scheme due to varying concentrations and pumping effects . The world has been estimated to contain about 15 million tonnes
of lithium reserves , while 65 million tonnes of known resources are reasonable . A total of 75 % of everything can typically be found in the ten largest
deposits of the world . Another study noted that 83 % of the geological resources of lithium are located in six brine , two pegmatite , and two sedimentary
deposits . Deposits are found in South America throughout the Andes mountain chain . Chile is the leading producer , followed by Argentina . Both countries
recover lithium from brine pools .
</item 15>

<item 16>
Lithium
Lithium - wikipedia Lithium Jump to : navigation , search This article is about the chemical element . For the use of lithium as a medication , see Lithium (
medication ) . For other uses , see Lithium ( disambiguation ) . It has been suggested that Lithium as an investment be merged into this article . ( Discuss )
Proposed since June 2017 . Lithium , Li Lithium floating in oil General properties Pronunciation / ˈlɪθiəm / ​ ( LI - thee - əm ) Appearance silvery - white
Standard atomic weight ( A ) ( 7000693800000000000 ♠ 6.938 , 7000699700000000000 ♠ 6.997 ) conventional : 7000694000000000000 ♠ 6.94 Lithium in the periodic
table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium
Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium
</item 16>

<item 17>
Lithium
Extraction ( edit ) Lithium salts are extracted from water in mineral springs , brine pools , and brine deposits . Lithium is present in seawater , but
commercially viable methods of extraction have yet to be developed . Another potential source of lithium is the leachates of geothermal wells , which are
carried to the surface . Recovery of lithium has been demonstrated in the field ; the lithium is separated by simple filtration . The process and environmental
costs are primarily those of the already - operating well ; net environmental impacts may thus be positive . Uses ( edit ) Estimates of global lithium uses in
2015 Ceramics and glass ( 32 % ) Batteries ( 35 % ) Lubricating greases ( 9 % ) Continuous casting ( 5 % ) Air treatment ( 5 % ) Polymers ( 4 % ) Primary
aluminum production ( 1 % ) Pharmaceuticals ( < 1 % ) Other ( 9 % ) Ceramics and glass ( edit ) Lithium oxide is widely used as a flux for processing silica ,
reducing the melting point and viscosity of the material and leading to glazes with improved physical properties including low coefficients of thermal expansion
.
</item 17>

<item 18>
Lithium
1 Pyrotechnics 5.6. 2 Air purification 5.6. 3 Optics 5.6. 4 Organic and polymer chemistry 5.6. 5 Military applications 5.7 Nuclear 5.8 Medicine 6 Biological
role 7 Precautions 7.1 Regulation 8 See also 9 Notes 10 References 11 External links Properties ( edit ) Atomic and physical ( edit ) Lithium ingots with a thin
layer of black nitride tarnish Like the other alkali metals , lithium has a single valence electron that is easily given up to form a cation . Because of this ,
lithium is a good conductor of heat and electricity as well as a highly reactive element , though it is the least reactive of the alkali metals . Lithium 's low
reactivity is due to the proximity of its valence electron to its nucleus ( the remaining two electrons are in the 1s orbital , much lower in energy , and do
not participate in chemical bonds ) . Lithium metal is soft enough to be cut with a knife .
</item 18>

<item 19>
Lithium
Lithium hydroxide is a strong base and , when heated with a fat , produces a soap made of lithium stearate . Lithium soap has the ability to thicken oils , and
it is used to manufacture all - purpose , high - temperature lubricating greases . Metallurgy ( edit ) Lithium ( e.g. as lithium carbonate ) is used as an
additive to continuous casting mould flux slags where it increases fluidity , a use which accounts for 5 % of global lithium use ( 2011 ) . Lithium compounds
are also used as additives ( fluxes ) to foundry sand for iron casting to reduce veining . Lithium ( as lithium fluoride ) is used as an additive to aluminium
smelters ( Hall -- Héroult process ) , reducing melting temperature and increasing electrical resistance , a use which accounts for 3 % of production ( 2011 ) .
When used as a flux for welding or soldering , metallic lithium promotes the fusing of metals during the process and eliminates the forming of oxides by
absorbing impurities .
</item 19>

<item 20>
The excerpt is a bibliography on lithium, citing sources about its statistics, natural occurrence, extraction from seawater, availability and resources,
including USGS, academic and industry publications. It also references a 1984 study of lithium bioaccumulation in marine organisms across European, American and
Asian coasts, an 1800 mineralogical paper, and information on petalite. A few citations concern lithium in brown-dwarf and L-dwarf classification.
</item 20>
=== END ITEM id=c6e5bc7eb1b841f9 ===

=== ITEM id=c8f50c8659a786f7 ===
Gold sentences and facts:
Sentence 0:  In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
  Fact 0.0: In 2003, a person referred to as "he" received an award for his actions during the Battle of Qala-i-Jangi.
  Fact 0.1: The Battle of Qala-i-Jangi took place in late November to early December 2001.
Sentence 1: The Battle of Qala-i-Jangi (also incorrectly referred to as the "Battle of Mazar-i-Sharif") was a prisoner-of-war camp uprising that took place between November 25 and December 1, 2001, in northern Afghanistan, following the armed intervention by United States-led coalition forces to try to overthrow the Taliban's Islamic Emirate of Afghanistan, which it had accused of harboring al-Qaeda operatives.
  Fact 1.0: The Battle of Qala-i-Jangi is also incorrectly referred to as the "Battle of Mazar-i-Sharif".
  Fact 1.1: The Battle of Qala-i-Jangi was a prisoner-of-war camp uprising.
  Fact 1.2: The Battle of Qala-i-Jangi took place between November 25 and December 1, 2001.
  Fact 1.3: The Battle of Qala-i-Jangi took place in northern Afghanistan.
  Fact 1.4: The Battle of Qala-i-Jangi followed the armed intervention by United States-led coalition forces.
  Fact 1.5: The United States-led coalition forces intervened with armed forces to try to overthrow the Taliban's Islamic Emirate of Afghanistan.
  Fact 1.6: The coalition forces had accused the Taliban's Islamic Emirate of Afghanistan of harboring al-Qaeda operatives.

Retrieved items:
<item 1>
Thomas Merton Award
The Thomas Merton Award has been awarded since 1972 by the Thomas Merton Center for Peace and Social Justice in Pittsburgh, United States.

 It is named after Thomas Merton and is given annually to "national and international individuals struggling for justice."
</item 1>

<item 2>
The Lion (2010 novel)
The Lion is a 2010 novel by American author Nelson DeMille.

 It is the fifth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "Wild Fire".

 The Lion is followed by DeMille’s 2012 novel, "The Panther".
</item 2>

<item 3>
2003 Marriott Hotel bombing
The 2003 Marriott Hotel bombing occurred on 5 August 2003 in Mega Kuningan, South Jakarta, Indonesia.

 A suicide bomber detonated a car bomb outside the lobby of the JW Marriott Hotel, killing twelve people and injuring 150.

 Those killed were mostly Indonesian, with the exception of one Dutch man.

 The hotel was viewed as a Western symbol, and had been used by the United States embassy for various events.

 The hotel was closed for five weeks and reopened to the public on 8 September.
</item 3>

<item 4>
Combat Terrorist Organization
Combat Terrorist Organization or Autonomous Combat Terrorist Organization (rus.

 Боевая Террористическая Организация) was a Russian radical Neo-Nazi terrorist group based in Saint Petersburg from 9 August 2003 to 2006.

 It was formed by two members of the "Mad Crowd" skinhead organization, Dmitriy Borovikov and Voevodin Alexey.
</item 4>

<item 5>
The Good Terrorist
The Good Terrorist is a 1985 political novel written by the British novelist Doris Lessing.

 It was first published in September that year by Jonathan Cape in the United Kingdom and by Alfred A. Knopf in the United States.

 The book's protagonist is the naïve drifter Alice, who squats with a group of radicals in London and is drawn into their terrorist activities.
</item 5>

<item 6>
Mark E. Mitchell
Mark E. Mitchell is the current Acting Assistant Secretary of Defense for Special Operations and Low-Intensity Conflict of the United States Department of
Defense.

 A retired Colonel, Mitchell was the first member of the United States Army to be awarded the Distinguished Service Cross during the War in Afghanistan and was
the first to receive the award since the Vietnam War.

 In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
</item 6>

<item 7>
National Intelligence Reform Medal
The National Intelligence Reform Medal is an award of the United States Intelligence Community's National Intelligence Awards Program that recognizes
extraordinary service in implementing the Intelligence Reform and Terrorism Prevention Act.

 The medal ranks below the National Intelligence Superior Service Medal, but above the National Intelligence Exceptional Achievement Medal.

 Established 23 May 2007 with the creation of the National Intelligence Awards Program, it was retired in November 2010.
</item 7>

<item 8>
The Panther (novel)
The Panther is a 2012 novel by American author Nelson DeMille.

 It is the sixth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "The Lion".

 The Panther is followed by DeMille’s 2015 novel, "Radiant Angel".

 Also featured in this novel is DeMille’s other fictional character, Paul Brenner, who appears in The General's Daughter and Up Country.
</item 8>

<item 9>
Sayeed Salahudeen
Syed Mohammed Yusuf Shah, popularly known as Syed Salahudeen, is the head of Hizb-ul-Mujahideen, a terrorist group operating in Kashmir, and head of an alliance
of anti-India militant groups, the United Jihad Council, that works to annex the Indian state of Jammu and Kashmir to Pakistan .

 Salahuddin vowed to block any peaceful resolution to the Kashmir conflict, threatened to train more Kashmiri suicide bombers, and vowed to turn the Kashmir
valley “into a graveyard for Indian forces.”

 He is listed on the NIA Most Wanted list.

 On 26 June 2017, he was named as a Specially Designated Global Terrorist by the US Department Of State.

 After being designated as a Global terrorist, he addressed the Pakistani Media at Muzaffarabad’s Centre Press Club, claiming that "The declaration was a joint
move by the US, Israel, and India to express their animosity towards Pakistan."
</item 9>

<item 10>
Matthew O'Neill (filmmaker)
Matthew O'Neill is a documentary filmmaker best known for his work on the HBO film "Baghdad ER", for which he and co-creator Jon Alpert won three Emmy Awards.
</item 10>

<item 11>
Operation Barras
Operation Barras was a British Army operation that took place in Sierra Leone on 10 September 2000, during the late stages of that nation's civil war.

 The operation aimed to release five British soldiers of the Royal Irish Regiment who had been held by a militia group known as the "West Side Boys".

 The soldiers were part of a patrol that was returning from a visit to Jordanian peacekeepers attached to the United Nations Mission in Sierra Leone (UNAMSIL)
at Masiaka on 25 August 2000 when they turned off the main road and down a track towards the village of Magbeni.

 There the patrol was overwhelmed by a large number of heavily armed rebels, taken prisoner, and transported to Gberi Bana on the opposite side of Rokel Creek.
</item 11>

<item 12>
Iraultza
Iraultza (Basque for Revolution) was a small Basque militant armed group of leftist tendency.

 Seven of the group would die preparing explosive devices.

 On June 27, 1986, a bomb claimed by Iraultza mangled a young worker called José Miguel Moros Peña in Portugalete.

 The victim would die in Cruces Hospital (Barakaldo) on August 13, 1986.

 The group is also known for being described by the United States Government as "probably [having] committed more bombings against American business interests
than any other European terrorist group".

 Soon after, the group, which had been active for about a decade with small attacks of explosives that never aimed to cause any personal injuries, announced its
dissolution.

 When the group was operational, it is estimated that it had approximately 20 members.
</item 12>

<item 13>
National Intelligence Medal of Achievement
The National Intelligence Medal of Achievement is an award that was presented to members of the United States Intelligence Community, both civilian and
military, to recognize significant acts of service to the community as a whole.

 The National Intelligence Medal of Achievement was replaced with the equivalent National Intelligence Exceptional Achievement Medal, during the restructuring
of the National Intelligence Community Awards (NICA) Program, with the revision of Intelligence Community Directive 655 (National Intelligence Awards Program)
in 2012.
</item 13>

<item 14>
Operation Cold Comfort
During World War II, Operation Cold Comfort was a failed SAS raid that began with a parachute drop north of Verona on February 17, 1945.

 It was later renamed Zombie.
</item 14>

<item 15>
The Lion's Game
The Lion's Game is a 2000 novel by American author Nelson DeMille.

 It is the second of DeMille's novels to feature the detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New
York City.

 The 2000 novel The Lion’s Game is the sequel to Plum Island and is followed by the 2004 book Night Fall.

 The book also briefly mentions events from other DeMille novels like "The Charm School" and "The Gold Coast", that aren't strictly part of the Corey-universe.
</item 15>

<item 16>
Orlov let
Orlov let ("Eagle's Flight") was the name of an anti-terrorist operation conducted by the Montenegrin police to arrest a group of Albanians who planned
terrorist attacks and an armed conflict in Albanian-inhabited parts of Montenegro.

 The group of 17 people planned operations from 2004 to their arrest on the night of 10/11 September 2006.

 Weapons and explosive material were found in police raids.

 The group's main operative was the destroying of cultural and religious buildings (Orthodox) in Albanian-inhabited territory.

 The group was organised by an Albanian association based in Detroit, and members of the Kosovo Liberation Army, from which they received financial aid and
smuggled arms into Montenegro.

 The group was given a total sentence of 51 years of prison.

 Relations between the state and the Albanian minority strained after the event.
</item 16>

<item 17>
Battle of Qala-i-Jangi
The Battle of Qala-i-Jangi (also incorrectly referred to as the "Battle of Mazar-i-Sharif") was a prisoner-of-war camp uprising that took place between November
25 and December 1, 2001, in northern Afghanistan, following the armed intervention by United States-led coalition forces to try to overthrow the Taliban's
Islamic Emirate of Afghanistan, which it had accused of harboring al-Qaeda operatives.
</item 17>

<item 18>
Enemy Combatant (book)
Enemy Combatant is a memoir by British Muslim, Moazzam Begg, co-written by Victoria Brittain, former Associate Foreign Editor for "The Guardian", about Begg's
detention by the government of the United States of America in Bagram Detention Facility and at Camp Echo, Guantanamo Bay and his life prior to that detention.

 It was published in Britain as "Enemy Combatant: A British Muslim's Journey To Guantanamo and Back" (ISBN  ), and in the US as "Enemy Combatant: My
Imprisonment at Guantanamo, Bagram, and Kandahar" (ISBN  ).

 In the US, the foreword was written by David Ignatius of The Washington Post.
</item 18>

<item 19>
Soldiers of Egypt
Soldiers of Egypt (Ajnad Misr in Arabic) is an active Salafist Islamist militant group that has been operating near Cairo, Egypt.

 The groups was founded by Humam Muhammed in 2013, after he split away from the Ansar Bait al-Maqdis militant group.

 The group claims that its attacks are "retribution" for the August 2013 Rabaa Massacre; notably, the group targets only security forces.

 It has warned civilians of the presence of bombs that it has placed.

 The Cairo Court for Urgent Matters declared the group a terrorist group on 22 May 2014.

 It has been a Proscribed Organisation in the United Kingdom under the Terrorism Act 2000 since November 2014.

 The United States Department of State designated it a terrorist organization on 18 December 2014.
</item 19>

<item 20>
The Great War for Civilisation
The Great War for Civilisation: The Conquest of the Middle East is a book published in 2005 by the award-winning English journalist Robert Fisk.

 The book is a compilation of many of the articles Fisk wrote when he was serving as a correspondent in the Middle East for "The Times" and "The Independent".

 The book revolves around several key themes regarding the history of the modern Middle East: the Arab-Israeli conflict, the Soviet invasion of Afghanistan, the
Persian Gulf War as well as the 2003 Iraq War (United States invasion of Iraq) as well as other regional conflicts such as the Armenian Genocide and the
Algerian Civil War.

 The "Great War for Civilisation" is the second book Fisk has written about the Middle East with the first one, "Pity the Nation", (Nation Books, 2002) being
about the Lebanese Civil War.
</item 20>
=== END ITEM id=c8f50c8659a786f7 ===

=== ITEM id=c2c855e2aa8db3fe ===
Gold sentences and facts:
Sentence 0: German autobahns have no federally mandated speed limit for some classes of vehicles . However , limits are posted ( and enforced ) in areas that are urbanized , substandard , accident - prone , or under construction . On speed - unrestricted stretches , an advisory speed limit ( Richtgeschwindigkeit ) of 130 kilometres per hour ( 81 mph ) applies . While going faster is not illegal as such in the absence of a speed limit , it can cause an increased liability in the case of an accident ; courts have ruled that an `` ideal driver '' who is exempt from absolute liability for `` inevitable '' tort under the law would not exceed Richtgeschwindigkeit .
  Fact 0.0: German autobahns have no federally mandated speed limit for some classes of vehicles.
  Fact 0.1: Speed limits are posted in areas that are urbanized.
  Fact 0.2: Speed limits are posted in areas that are substandard.
  Fact 0.3: Speed limits are posted in areas that are accident-prone.
  Fact 0.4: Speed limits are posted in areas that are under construction.
  Fact 0.5: Posted speed limits are enforced.
  Fact 0.6: On speed-unrestricted stretches, an advisory speed limit applies.
  Fact 0.7: The advisory speed limit is called Richtgeschwindigkeit.
  Fact 0.8: The advisory speed limit is 130 kilometres per hour (81 mph).
  Fact 0.9: Going faster is not illegal as such in the absence of a speed limit.
  Fact 0.10: Going faster can cause an increased liability in the case of an accident.
  Fact 0.11: Courts have ruled that an 'ideal driver' is exempt from absolute liability for 'inevitable' tort under the law.
  Fact 0.12: Courts have ruled that an 'ideal driver' would not exceed Richtgeschwindigkeit.

Retrieved items:
<item 1>
Autobahn
Tarek Al - Wazir , head of the Green Party in Hesse , and currently the Hessian Transport Minister has stated that `` the speed limit in Germany has a similar
status as the right to bear arms in the American debate ... At some point , a speed limit will become reality here , and soon we will not be able to remember
the time before . It 's like the smoking ban in restaurants . '' Early history ( edit ) The Weimar Republic had no federally required speed limits . The first
crossroads - free road for motorized vehicles only , now A555 between Bonn and Cologne , had a 120 km / h ( 75 mph ) limit when it opened in 1932 . In October
1939 , the Nazis instituted the first national maximum speed limit , throttling speeds to 80 km / h ( 50 mph ) in order to conserve gasoline for the war effort
. After the war , the four Allied occupation zones established their own speed limits until the divided East German and West German republics were constituted
in 1949 ; initially , the Nazi speed limits were restored in both East and West Germany .
</item 1>

<item 2>
Autobahn
Adjacent nations with unlimited speed autobahns , Austria and Switzerland , imposed permanent 130 km / h ( 81 mph ) limits after the crisis . However , after
the crisis eased in 1974 , the upper house of the German parliament , which was controlled by conservative parties , successfully resisted the imposition of a
permanent mandatory limit supported by Chancellor Brandt . The upper house insisted on a 130 km / h ( 81 mph ) recommended limit until a thorough study of the
effects of a mandatory limit could be conducted . Accordingly , the Federal Highway Research Institute conducted a multiple - year experiment , switching
between mandatory and recommended limits on two test stretches of autobahn . In the final report issued in 1977 , the Institute stated the mandatory speed limit
could reduce the autobahn death toll but there would be economic impacts , so a political decision had to be made due to the trade - offs involved . At that
time , the Federal Government declined to impose a mandatory limit . The fatality rate trend on the German autobahn mirrored those of other nations ' motorways
that imposed a general speed limit .
</item 2>

<item 3>
Autobahn
Certain stretches have lower speed limits during wet weather . Some areas have a speed limit of 120 km / h ( 75 mph ) in order to reduce noise pollution during
overnight hours ( usually 10pm -- 6am ) or because of increased traffic during daytime ( 6am -- 8pm ) . Dynamic traffic signs on an Autobahn Some limits were
imposed to reduce pollution and noise . Limits can also be temporarily put into place through dynamic traffic guidance systems that display the according
message . More than half of the total length of the German autobahn network has no speed limit , about one third has a permanent limit , and the remaining parts
have a temporary or conditional limit . Some cars with very powerful engines can reach speeds of well over 300 km / h ( 190 mph ) . Major German car
manufacturers , except Porsche , follow a gentlemen 's agreement by electronically limiting the top speeds of their cars -- with the exception of some top of
the range models or engines -- to 250 km / h ( 155 mph ) .
</item 3>

<item 4>
Autobahn
, 130 km / h ( 81 mph ) freeway advisory limit , 100 km / h ( 62 mph ) on other rural roads , and 0.05 percent BAC ) . Since reunification ( edit ) In 1993 ,
the Social democratic - Green Party coalition controlling the State of Hesse experimented with a 90 km / h ( 56 mph ) limit on autobahns and 80 km / h ( 50 mph
) on other rural roads . These limits were attempts to reduce ozone pollution . During his term of office ( 1998 to 2005 ) as Chancellor of Germany , Gerhard
Schröder opposed an autobahn speed limit , famously referring to Germany as an Autofahrernation ( a `` nation of drivers '' ) . In October 2007 , at a party
congress held by the Social Democratic Party of Germany , delegates narrowly approved a proposal to introduce a blanket speed limit of 130 km / h ( 81 mph ) on
all German autobahns .
</item 4>

<item 5>
Autobahn
The results are shown below : Average speed Autobahn cross-section Speed regulation 130 km / h advisory 120 km / h mandatory Vehicle class A9 ( 6 lanes ) A10 (
4 lanes ) Automobiles 141.8 km / h ( 88 mph ) 116.5 km / h ( 72 mph ) Trucks 88.2 km / h ( 55 mph ) 88.0 km / h ( 55 mph ) Buses 97.7 km / h ( 61 mph ) 94.4 km
/ h ( 59 mph ) All vehicles 131.9 km / h ( 82 mph ) 110.1 km / h ( 68 mph ) At peak times on the `` free - flowing '' section of A9 , over 60 % of road users
exceeded the recommended 130 km / h ( 81 mph ) maximum speed , more than 30 % of motorists exceeded 150 km / h ( 93 mph ) , and more than 15 % exceeded 170 km /
h ( 106 mph ) -- in other words the so - called `` 85th - percentile speed '' was in excess of 170 km / h .
</item 5>

<item 6>
Autobahn
Der Spiegel . 2008 - 04 - 09 . Retrieved 2014 - 03 - 21 . From now on , the maximum speed allowed is 120 kilometers per hour ( 75 miles per hour ) . In
practical terms , the change is not a big one -- it only affects 11 kilometers ( 6.8 miles ) of autobahn connecting the cities of Bremen and Bremerhaven . The
rest of the tiny city - state 's 49 kilometers ( 30.5 miles ) of autobahn has long had speed restrictions aimed at fighting congestion , noise and pollution .
Jump up ^ Manfred Kühnappel . `` Als erstes Bundesland : Bremen führt Tempolimit ein '' . RP ONLINE . Retrieved 14 April 2016 . Jump up ^ Chris Wevers . ``
Tensions Rise in The Heartland of German Automotive Industry '' . GTspirit . Retrieved 14 April 2016 . Jump up ^ `` bw-fairs.de : The automotive industry in
Baden - Württemberg '' . Retrieved 14 April 2016 .
</item 6>

<item 7>
Autobahn
However , Baden - Württemberg is an important location for the German motor industry , including the headquarters of Daimler AG and Porsche ; the ruling
coalition ultimately decided against a state - level limit on its 675 kilometres ( 419 mi ) of speed - unlimited roads -- arguing for nationwide speed limit
instead . In 2014 , the conservative - liberal ruling coalition of Saxony confirmed its rejection of a general speed limit on autobahns , instead advocating
dynamic traffic controls where appropriate . Between 2010 and 2014 in the State of Hesse , transportation ministers Dieter Posch and his successor Florian
Rentsch , both members of the Free Democratic Party , removed or raised speed limits on several sections of autobahn following regular 5 - year reviews of speed
limit effectiveness ; some sections just prior to the installation of Tarek Al - Wazir ( Green Party ) as Transportation Minister in January 2014 as part of an
uneasy CDU - green coalition government .
</item 7>

<item 8>
Autobahn
The world record of 432 kilometres per hour ( 268 mph ) set by Rudolf Caracciola on this stretch just prior to the accident remains one of the highest speeds
ever achieved on a public motorway . A similar intent in the 1930s existed for a ten - kilometre stretch of what is today Bundesautobahn 9 just south of Dessau
-- called the Dessauer Rennstrecke -- had bridges with no piers , meant for land speed record cars like the Mercedes - Benz T80 to have made a record attempt in
January 1940 , abandoned due to the outbreak of World War II in Europe four months earlier .
</item 8>

<item 9>
Autobahn
In 2006 , speeds were recorded using automated detection loops in the State of Brandenburg at two points : on a six - lane section of A9 near Niemegk with a 130
km / h ( 81 mph ) advisory speed limit ; and on a four - lane section of A10 bypassing Berlin near Groß Kreutz with a 120 km / h ( 75 mph ) mandatory limit .
</item 9>

<item 10>
Autobahn
The official German term is Bundesautobahn ( plural Bundesautobahnen , abbreviated BAB ) , which translates as `` federal motorway '' . The literal meaning of
the word Bundesautobahn is `` Federal Auto ( mobile ) Track '' . German autobahns have no federally mandated speed limit for some classes of vehicles . However
, limits are posted ( and enforced ) in areas that are urbanized , substandard , accident - prone , or under construction . On speed - unrestricted stretches ,
an advisory speed limit ( Richtgeschwindigkeit ) of 130 kilometres per hour ( 81 mph ) applies . While going faster is not illegal as such in the absence of a
speed limit , it can cause an increased liability in the case of an accident ; courts have ruled that an `` ideal driver '' who is exempt from absolute
liability for `` inevitable '' tort under the law would not exceed Richtgeschwindigkeit . A 2008 estimate reported that 52 % of the autobahn network had only
the advisory speed limit , 15 % had temporary speed limits due to weather or traffic conditions , and 33 % had permanent speed limits .
</item 10>

<item 11>
Autobahn
Some speed limits are implemented on different autobahns . Certain limits are imposed on some classes of vehicles : 60 km / h ( 37 mph ) Buses carrying standing
passengers Motorcycles pulling trailers 80 km / h ( 50 mph ) Vehicles with maximum allowed weight exceeding 3.5 t ( except passenger cars ) Passenger cars and
trucks with trailers Buses 100 km / h ( 62 mph ) Passenger cars pulling trailers certified for 100 km / h Buses certified for 100 km / h not towing trailers
Additionally , speed limits are posted at most on - and off - ramps and interchanges and other danger points like sections under construction or in need of
repair . Where no general limit is required , the advisory speed limit is 130 km / h ( 81 mph ) , referred to in German as the Richtgeschwindigkeit . The
advisory speed is not enforceable ; however , being involved in an accident driving at higher speeds can lead to the driver being deemed at least partially
responsible due to `` increased operating danger '' ( Erhöhte Betriebsgefahr ) .
</item 11>

<item 12>
Autobahn
Nearly all exits are to the right . The earliest motorways were flanked by shoulders about 60 centimetres ( 24 in ) in width , constructed of varying materials
; right - hand shoulders on many autobahns were later retrofitted to 120 centimetres ( 47 in ) in width when it was realized cars needed the additional space to
pull off the autobahn safely . In the postwar years , a thicker asphaltic concrete cross-section with full paved hard shoulders came into general use . The top
design speed was approximately 160 km / h ( 99 mph ) in flat country but lower design speeds were used in hilly or mountainous terrain . A flat - country
autobahn that was constructed to meet standards during the Nazi period , could support the speed of up to 150 km / h ( 93 mph ) on curves . The current autobahn
numbering system in use in Germany was introduced in 1974 . All autobahns are named by using the capital letter A , which simply stands for `` Autobahn ''
followed by a blank and a number ( for example A 8 ) . The main autobahns going all across Germany have a single digit number .
</item 12>

<item 13>
Autobahn
These limiters can be deactivated , so speeds up to 300 km / h ( 190 mph ) might arise on the German autobahn , but due to other traffic , such speeds are
generally not attainable except during certain times like between 10 p.m. and 6 a.m. or on Sundays ( when trucks drivers have to rest by law ) . Furthermore ,
there are certain autobahn sections which are known for having light traffic , making such speeds attainable during most days ( especially some of those located
in Eastern Germany ) . Most unlimited sections of the autobahn are located outside densely populated areas . Vehicles with a top speed less than 60 km / h ( 37
mph ) ( such as quads , low - end microcars , and agricultural / construction equipment ) are not allowed to use the autobahn , nor are motorcycles and scooters
with low engine capacity regardless of top speed ( mainly applicable to mopeds which are typically limited to 25 or 45 km / h anyway ) . To comply with this
limit , heavy - duty trucks in Germany ( e.g. mobile cranes , tank transporters etc . )
</item 13>

<item 14>
Autobahn
After the world wars ( edit ) In December 1952 the West German legislature voted to abolish all national speed limits , seeing them as Nazi relics , reverting
to State - level decisions . National limits were reestablished incrementally . The 50 km / h ( 31 mph ) urban limit was enacted in 1956 , effective in 1957 .
The 100 km / h ( 62 mph ) limit on rural roads -- except autobahns -- became effective in 1972 . Oil crisis of the 1970s ( edit ) Just prior to the 1973 oil
crisis , Germany , Switzerland , and Austria all had no general speed restriction on autobahns . During the crisis , like other nations , Germany imposed
temporary speed restrictions ; for example , 100 km / h ( 62 mph ) on autobahns effective November 13 , 1973 . Automakers projected a 20 % plunge in sales ,
which they attributed in part to the lowered speed limits . The 100 km / h limit championed by Transportation Minister Lauritz Lauritzen lasted 111 days .
</item 14>

<item 15>
Speed limit
This speed zone is scheduled to be activated November 2016 . Roads without speed limits ( edit ) German border crossing sign showing 50 km / h ( 31 mph ) limit
in built - up areas , 100 km / h ( 62 mph ) in rural areas , but a legal advisory 130 km / h ( 81 mph ) limit for the Autobahn ( motorway ) , increasing
liability in the case of an accident from driving faster Just over half of the German autobahns have only an advisory speed limit ( called in German
Richtgeschwindigkeit ) , 15 % have temporary speed limits due to weather or traffic conditions and 33 % have permanent speed limits , according to 2008
estimates . German federal highways and any road outside of towns which is either a dual carriageway or features at least two lanes per direction do have a
general speed limit of 100 km / h . Usually it is reduced to 80 km / h at Allée - streets ( federal highways bordered by trees or bushes on one or both sites )
.
</item 15>

<item 16>
Autobahn
The Federal Road Research Institute ( Bundesanstalt für Straßenwesen ) solicited information about speed regulations on autobahns from the sixteen States and
reported the following , comparing the years 2006 and 2008 : Parameter 2006 2008 Change Autobahn Carriageway - Km 24,735 km 25,240 km + 505 km Advisory Limit
Only 69.2 % 65.5 % - 580 km Variable Limit ( with Advisory Maximum ) 4.2 % 4.1 % - 5 km Permanent or Conditional Speed Limit 26.7 % 30.4 % + 1,090 km Except at
construction sites , the general speed limits , where they apply , are usually between 100 km / h ( 62 mph ) and 130 km / h ( 81 mph ) ; construction sites
usually have a speed limit of 80 km / h ( 50 mph ) but the limit may be as low as 60 km / h ( 37 mph ) . In rare cases , sections may have limits of 40 km / h (
25 mph ) , or on one ramp 30 km / h ( 19 mph ) .
</item 16>

<item 17>
Autobahn
The penalty increase followed uproar after an infamous fatal crash on Autobahn 5 in 2003 . In a traffic jam , drivers must form an emergency lane (
Rettungsgasse ) to allow emergency services to reach the scene of an accident . This improvised alley is to be created on the dividing line between the two
leftmost lanes . It is unlawful to stop for any reason on the autobahn , except for emergencies and when unavoidable , like traffic jams or being involved in an
accident . This includes stopping on emergency lanes . Running out of fuel is considered an avoidable occurrence , as by law there are petrol stations directly
on the autobahn approximately every 50 -- 55 km ( 31 -- 34 mi ) . Drivers may face fines and up to six months ' suspension , should it come to a stop that was
deemed unnecessary by the police . In some cases ( if there is a direct danger to life and limb or property e.g. cars and highway infrastructure ) it may also
be considered a crime and the driver could receive a prison sentence ( up to 5 years ) . Overtaking on the right ( undertaking ) is strictly forbidden , except
when stuck in traffic jams .
</item 17>

<item 18>
Autobahn
mobile cranes , tank transporters etc . ) often have a maximum design speed of 62 km / h ( 39 mph ) ( usually denoted by a round black - on - white sign with ``
62 '' on it ) , along with flashing orange beacons to warn approaching cars that they are travelling slowly . There is no general minimum speed but drivers are
not allowed to drive at an unnecessarily low speed as this would lead to significant traffic disturbance and an increased collision risk . Public debate ( edit
) German national speed limits have a historical association with war - time restrictions and deprivations , the Nazi era , and the Soviet era in East Germany .
`` Free driving for free citizens '' ( `` freie Fahrt für freie Bürger '' ) , a slogan promoted by the German Auto Club since the 1970s , is a popular slogan
among those opposing autobahn speed restrictions .
</item 18>

<item 19>
Autobahn
Retrieved 14 April 2016 . Jump up ^ `` Autobahn speed limits : Germany 's love of the fast lane '' . BBC News . Retrieved 14 April 2016 . Jump up ^ `` Vorerst
kein generelles Tempolimit auf Autobahnen ( For Now , No General Speed Limit on Autobahns ) '' . Stuttgarter Zeitung. 2011 - 08 - 20 . Retrieved 2014 - 04 - 07
. Die grün - rote Landesregierung plant kein generelles Tempolimit auf den Autobahnen .
</item 19>

<item 20>
Autobahn
Truck stop Scandinavian Park off the A 7 Rest area Dammer Berge on the A 1 Rest areas and truck stops are marked several times , starting several kilometres in
advance , and with larger signs that often include icons announcing what kinds of facilities travellers can expect . Speed limits ( edit ) Autobahn with three
separate lanes in each direction and an emergency lane On the autobahns there is an advisory speed limit ( Richtgeschwindigkeit ) of 130 km / h ( unless
otherwise regulated by signs ) . The `` limits no longer apply '' ( Ende aller Streckenverbote ) sign , indicating a return to the default speed , while lifting
all other limits as well ( all limits are indicated by round signs with red border ) . GPS tracks colored according to speed show considerable speed differences
at an autobahn crossing Germany 's autobahns are famous for being among the few public roads in the world without blanket speed limits for cars and motorcycles
. As such , they are important German cultural identifiers , `` ... often mentioned in hushed , reverential tones by motoring enthusiasts and looked at with a
mix of awe and terror by outsiders . '' Some speed limits are implemented on different autobahns .
</item 20>
=== END ITEM id=c2c855e2aa8db3fe ===
