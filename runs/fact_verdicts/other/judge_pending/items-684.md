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

=== ITEM id=4ceccb7cca655562 ===
Gold sentences and facts:
Sentence 0: The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was called a spirit of the original material .
  Fact 0.0: The term spirit used for alcohol stems from Middle Eastern alchemy.
  Fact 0.1: Middle Eastern alchemists were more concerned with medical elixirs than with transmuting lead into gold.
  Fact 0.2: The vapor given off and collected during an alchemical process was called a spirit of the original material.
  Fact 0.3: Distillation of alcohol is an example of such an alchemical process.

Retrieved items:
<item 1>
Distilled beverage
The History of Science and Technology . Houghton Mifflin Harcourt . p. 88 . ISBN 0 - 618 - 22123 - 9 . Jump up ^ Marcelin Berthelot Collection des anciens
alchimistes grecs ( 3 vol. , Paris , 1887 -- 1888 , p. 161 ) ^ Jump up to : Irfan Habib ( 2011 ) , Economic History of Medieval India , 1200 - 1500 , page 55 ,
Pearson Education ^ Jump up to : Haw , Stephen G. ( 2006 ) . `` Wine , women and poison '' . Marco Polo in China . Routledge . pp. 147 -- 148 . ISBN 978 - 1 -
134 - 27542 - 7 . Retrieved 2016 - 07 - 10 .
</item 1>

<item 2>
Distilled beverage
The production method was written in code , suggesting that it was being kept secret . In 1437 , `` burned water '' ( brandy ) was mentioned in the records of
the County of Katzenelnbogen in Germany . It was served in a tall , narrow glass called a Goderulffe . Claims upon the origin of specific beverages are
controversial , often invoking national pride , but they are plausible after the 12th century AD , when Irish whiskey and German brandy became available . These
spirits would have had a much lower alcohol content ( about 40 % ABV ) than the alchemists ' pure distillations , and they were likely first thought of as
medicinal elixirs . Consumption of distilled beverages rose dramatically in Europe in and after the mid-14th century , when distilled liquors were commonly used
as remedies for the Black Death . Around 1400 , methods to distill spirits from wheat , barley , and rye beers , a cheaper option than grapes , were discovered
.
</item 2>

<item 3>
Distilled beverage
Thus began the `` national '' drinks of Europe : jenever ( Belgium and the Netherlands ) , gin ( England ) , Schnaps ( Germany ) , grappa ( Italy ) , borovička
( Slovakia ) , horilka ( Ukraine ) , akvavit / snaps ( Scandinavia ) , vodka ( Poland and Russia ) , ouzo ( Greece ) , rakia ( the Balkans ) , and poitín (
Ireland ) . The actual names emerged only in the 16th century , but the drinks were well known prior to then . Government regulation ( edit ) It is legal to
distill beverage alcohol as a hobby for personal use in some countries , including New Zealand and the Netherlands . In the United States , it is illegal to
distill beverage alcohol without a license . In some parts of the U.S. , it is also illegal to sell a still without a license . However , all states allow
unlicensed individuals to make their own beer , and some also allow unlicensed individuals to make their own wine ( although making beer and wine is also
prohibited in some local jurisdictions ) .
</item 3>

<item 4>
Distilled beverage
Retrieved 2016 - 07 - 10 . The earliest possible period seems to be the Eastern Han dynasty ... the most likely period for the beginning of true distillation of
spirits for drinking in China is during the Jin and Southern Song dynasties Jump up ^ Taylor , F. Sherwood ( 1945 ) . `` The Evolution of the Still '' . Annals
of Science . 5 ( 3 ) : 186 . doi : 10.1080 / 00033794500201451 . ISSN 0003 - 3790 . ^ Jump up to : Ahmad Y. al - Hassan ( 2001 ) , Science and Technology in
Islam : Technology and applied sciences , pages 65 - 69 , UNESCO Jump up ^ Hassan , Ahmad Y. `` Alcohol and the Distillation of Wine in Arabic Sources '' .
History of Science and Technology in Islam . Retrieved 2014 - 04 - 19 . Jump up ^ The Economist : `` Liquid fire - The Arabs discovered how to distil alcohol .
</item 4>

<item 5>
Distilled beverage
Distilled beverage - wikipedia Distilled beverage Jump to : navigation , search `` Liquor '' redirects here . For sweetened and flavored alcoholic beverages ,
see Liqueur . For the novel series , see Liquor ( novel series ) . An old whiskey still A display of various distilled beverages in a supermarket Some single -
drink distilled beverage bottles available in Germany A distilled beverage , spirit , liquor , hard liquor or hard alcohol is an alcoholic beverage produced by
distillation of liquid drinks made with grains , fruit , or vegetables that have already gone through alcoholic fermentation . The distillation process purifies
the liquid and removes diluting components like water , for the purpose of increasing its proportion of alcohol content ( commonly expressed as alcohol by
volume , ABV ) . As distilled beverages contain significantly more alcohol , they are considered `` harder '' -- in North America , the term hard liquor is used
to distinguish distilled beverages from undistilled ones . As examples , this term does not include beverages such as beer , wine , mead , sake , or cider , as
they are fermented but not distilled . These all have a relatively low alcohol content , typically less than 15 % .
</item 5>

<item 6>
Distilled beverage
Consult your doctor on the benefits and risks of consuming alcohol in moderation . '' See also ( edit ) Liquor portal Drink portal Absinthe Akvavit Aguardiente
Alcoholic beverage Arak Arrack Awamori Baijiu / Shōchū / Soju Brandy Borovička Cachaça Eau de vie Er guo tou Fenny Freeze distillation Gin ( and Jenever )
Horilka Liquor store List of beverages Mamajuana Mezcal Moonshine Neutral grain spirit Orujo Pálinka Pisco Poitín Rakı Rakia Rum Rượu đế Schnapps Slivovitz
Vodka Whisky Tsikoudia Tsipouro References ( edit ) Jump up ^ `` distilled spirit - alcoholic beverage '' . Encyclopædia Britannica . Jump up ^ E. Gildemeister
and Fr . Hoffman , translated by Edward Kremers ( 1913 ) . The Volatile Oils. 1 . New York : Wiley . p. 203 . Jump up ^ Bryan H. Bunch and Alexander Hellemans (
2004 ) . The History of Science and Technology .
</item 6>

<item 7>
Distilled beverage
Forbes , Robert ( 1997 ) . Short History of the Art of Distillation from the Beginnings up to the Death of Cellier Blumenthal . Brill Academic Publishers . ISBN
90 - 04 - 00617 - 6 . Multhauf , Robert ( 1993 ) . The Origins of Chemistry . Gordon & Breach Science Publishers . ISBN 2 - 88124 - 594 - 3 . External links (
edit ) Wikimedia Commons has media related to Distilled beverages . History and Taxonomy of Distilled Spirits ( hide ) Alcoholic drinks History and production
History of alcohol History of alcoholic beverages History of beer History of wine History of Bordeaux wine History of Champagne History of Chianti History of
French wine History of Portuguese wine History of Rioja wine History of Sherry History of South African wine Production Alcohol industry Brewing Distillation
Drinking establishments Fermentation Winemaking Alcoholic drinks Fermented drink Beer Cider Mead Rice wine Sake Wine Other fermented drinks Distilled drink
Brandy Gin Liqueur Rum Tequila Vodka Whisky Other distilled drinks Fortified wine Madeira wine Marsala wine Port wine Sherry Vermouth Other fortified wines
Distilled drinks by
</item 7>

<item 8>
Distilled beverage
These all have a relatively low alcohol content , typically less than 15 % . Brandy is a spirit produced by the distillation of wine , and has an ABV of over 35
% . Other examples of distilled beverages include vodka , baijiu , gin , rum , tequila , mezcal , and whisky . ( Also see list of alcoholic drinks , and liquors
by national origin . ) Contents ( hide ) 1 Nomenclature 2 Etymology 3 History of distillation 3.1 Precursors 3.2 True distillation 3.3 Government regulation 3.4
Microdistilling 4 Flammability 5 Serving 6 Alcohol consumption by country 7 Health effects 7.1 Short - term effects 7.2 Long - term effects 8 See also 9
References 10 Bibliography 11 External links Nomenclature ( edit ) The term spirit refers to a distilled beverage that contains no added sugar and has at least
20 % alcohol by volume ( ABV ) . Distilled beverages bottled with added sugar and added flavorings , such as Grand Marnier , Frangelico , and American schnapps
, are known instead as liqueurs .
</item 8>

<item 9>
Distilled beverage
slivovitz 80 % -- 20 ° C ( 68 ° F ) 90 % or more -- 17 ° C ( 63 ° F ) -- neutral grain spirit Serving ( edit ) See also : Bartending terminology A row of
alcoholic beverages -- in this case , spirits -- in a bar Distilled beverages can be served : Neat -- at room temperature without any additional ingredient ( s
) Up -- shaken or stirred with ice , strained , and served in a stemmed glass . Down -- shaken or stirred with ice , strained , and served in a rocks glass . On
the rocks -- over ice cubes Blended or frozen -- blended with ice With a simple mixer , such as club soda , tonic water , juice , or cola As an ingredient of a
cocktail As an ingredient of a shooter With water With water poured over sugar ( as with absinthe ) Alcohol consumption by country ( edit ) Main article : List
of countries by alcohol consumption The World Health Organization measures and publishes alcohol consumption patterns in different countries . The WHO measures
alcohol consumed by persons 15 years of age or older and reports it on the basis of liters of pure alcohol consumed per capita in a given year in a country .
</item 9>

<item 10>
Distilled beverage
Distilled beverages generally have an alcohol concentration higher than 30 % . Beer and wine , which are not distilled beverages , are limited to a maximum
alcohol content of about 20 % ABV , as most yeasts can not reproduce when the concentration of alcohol is above this level ; as a consequence , fermentation
ceases at that point . Etymology ( edit ) The origin of `` liquor '' and its close relative `` liquid '' was the Latin verb liquere , meaning `` to be fluid ''
. According to the Oxford English Dictionary , an early use of the word in the English language , meaning simply `` a liquid '' , can be dated to 1225 . The
first use the OED mentions of its meaning `` a liquid for drinking '' occurred in the 14th century . Its use as a term for `` an intoxicating alcoholic drink ''
appeared in the 16th century . The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with
medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was
called a spirit of the original material .
</item 10>
=== END ITEM id=4ceccb7cca655562 ===

=== ITEM id=e4484da1cb32e082 ===
Gold sentences and facts:
Sentence 0: Marcel Émile Verdet (13 March 1824 – 3 June 1866) was a French physicist.
  Fact 0.0: Marcel Émile Verdet was born on 13 March 1824.
  Fact 0.1: Marcel Émile Verdet died on 3 June 1866.
  Fact 0.2: Marcel Émile Verdet was a French physicist.
Sentence 1:  Verdet did much to champion the early theory of the conservation of energy in France through his editorial supervision of the "Annales de chimie et de physique".
  Fact 1.0: Marcel Émile Verdet did much to champion the early theory of the conservation of energy in France.
  Fact 1.1: Marcel Émile Verdet championed this theory in France through his editorial supervision of the 'Annales de chimie et de physique'.
Sentence 2: Annales de chimie et de physique (French for "Annals of Chemistry and of Physics") is a scientific journal that was founded in Paris, France, in 1789 under the title "Annales de chimie".
  Fact 2.0: Annales de chimie et de physique is French for 'Annals of Chemistry and of Physics'.
  Fact 2.1: Annales de chimie et de physique is a scientific journal.
  Fact 2.2: Annales de chimie et de physique was founded in Paris, France, in 1789.
  Fact 2.3: Annales de chimie et de physique was founded under the title 'Annales de chimie'.

Retrieved items:
<item 1>
The Picture of Dorian Gray
The Picture of Dorian Gray is a philosophical novel by Oscar Wilde, first published complete in the July 1890 issue of "Lippincott's Monthly Magazine".

 The magazine's editor feared the story was indecent, and without Wilde's knowledge, deleted roughly five hundred words before publication.

 Despite that censorship, "The Picture of Dorian Gray" offended the moral sensibilities of British book reviewers, some of whom said that Oscar Wilde merited
prosecution for violating the laws guarding the public morality.

 In response, Wilde aggressively defended his novel and art in correspondence with the British press, although he personally made excisions of some of the most
controversial material when revising and lengthening the story for book publication the following year.
</item 1>

<item 2>
Christian de la Mazière
Christian de la Mazière (August 22, 1922 in Tunis – February 15, 2006) was a journalist and member of the Charlemagne Division of the Waffen SS.

 He is known for discussing his role in the documentary "The Sorrow and the Pity" and also wrote a book titled "The Captive Dreamer".

 At the start of the war, he served in the French Army and was later retained in the military of Vichy France until 1942.

 After being discharged, he worked for the fascist newspaper "Le Pays Libre", joining the Charlemagne Division just before the Liberation of Paris in 1944.

 He was taken prisoner in Pomerania by Polish forces in the Red Army.
</item 2>

<item 3>
The Rebel (book)
The Rebel (French: "L'Homme révolté" ) is a 1951 book-length essay by Albert Camus, which treats both the metaphysical and the historical development of
rebellion and revolution in societies, especially Western Europe.

 Camus relates writers and artists as diverse as Epicurus and Lucretius, Marquis de Sade, Georg Wilhelm Friedrich Hegel, Fyodor Dostoyevsky, Friedrich
Nietzsche, Max Stirner, André Breton, and others in an integrated, historical portrait of man in revolt.

 Examining both rebellion and revolt, which may be seen as the same phenomenon in personal and social frames, Camus examines several 'countercultural' figures
and movements from the history of Western thought and art, noting the importance of each in the overall development of revolutionary thought and philosophy.
</item 3>

<item 4>
Jacques Feyder
Jacques Feyder (] ; 21 July 1885 – 24 May 1948) was a Belgian actor, screenwriter and film director who worked principally in France, but also in the USA,
Britain and Germany.

 He was a leading director of silent films during the 1920s, and in the 1930s he became associated with the style of poetic realism in French cinema.

 He adopted French nationality in 1928.
</item 4>

<item 5>
Émile Verdet
Marcel Émile Verdet (13 March 1824 – 3 June 1866) was a French physicist.

 He worked in magnetism and optics, editing the works of Augustin-Jean Fresnel.

 Verdet did much to champion the early theory of the conservation of energy in France through his editorial supervision of the "Annales de chimie et de
physique".
</item 5>

<item 6>
Guglielmo Verdirame
Guglielmo Verdirame (born in Reggio di Calabria, Italy) is a Professor of International Law at King's College London in the Department of War Studies and the
School of Law.

 He was previously a university lecturer in law at the University of Cambridge, Faculty of Law, and a Fellow of the Lauterpacht Centre for International Law.

 He practises as a barrister at 20 Essex Street Chambers.
</item 6>

<item 7>
Annales de chimie et de physique
Annales de chimie et de physique (French for "Annals of Chemistry and of Physics") is a scientific journal that was founded in Paris, France, in 1789 under the
title "Annales de chimie".

 One of the early editors was the French chemist Antoine Lavoisier.

 In 1815, it became the "Annales de chimie et de physique", and was published under that name for the next 100 years.
</item 7>

<item 8>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 8>

<item 9>
La Belle Assemblée
La Belle Assemblée (in full La Belle Assemblée or, Bell's Court and Fashionable Magazine Addressed Particularly to the Ladies) was a British women's magazine
published from 1806 to 1837, founded by John Bell (1745–1831).
</item 9>

<item 10>
Guillaume Morissette
Guillaume Morissette (born 1984) is a Canadian fiction writer and poet based in Montreal, Quebec.

 His work has frequently been associated with the Alt Lit movement, with Dazed & Confused magazine describing him as "Canada's Alt Lit poster boy."

 He has published stories, poems and essays online and in print, in venues such as "Maisonneuve", "Little Brother", "Broken Pencil", "Shabby Doll House" and
"Thought Catalog", and was listed as one of CBC Books' "Writers to Watch" for 2014.
</item 10>

<item 11>
André Laguerre
Marc André Laguerre (February 21, 1915 – January 18, 1979) was a journalist and magazine editor, best known as the managing editor of "Sports Illustrated" from
1960 to 1974, during which time he oversaw the growth in the magazine from a niche publication to become the industry leader in weekly sports magazines.

 It was under his leadership that the annual "Sports Illustrated Swimsuit Issue" was first published.

 When he retired in 1974, he had been managing editor of the magazine for 704 issues, then a record among magazines published by Time, Inc., SI's parent
company.
</item 11>

<item 12>
Auguste Brancart
August or Auguste Brancart (21 July 1851 - 1894?)

 was a Belgian publisher of pornographic literature, credited with the first publication of "My Secret Life".

 He published translations of English pornography into French and vice versa for English publishers such as Edward Avery.

 He also published work of the Decadent movement such as "Monsieur Vénus" by Rachilde.
</item 12>

<item 13>
Frances Liardet
Frances E. Liardet is a writer and translator of Arabic literature.

 She studied Creative Writing at the University of East Anglia.

 She has translated several book-length works, including two books by the modernist Egyptian writer Edwar al-Kharrat and one by Nobel Prize winner Naguib
Mahfouz.
</item 13>

<item 14>
Elle (magazine)
Elle is a worldwide lifestyle magazine of French origin that focuses on fashion, beauty, health, and entertainment.

 "Elle" is also the world's best-selling fashion magazine.

 It was founded by Pierre Lazareff and his wife Hélène Gordon in 1945.

 The title, in French, means "she" or "her".
</item 14>

<item 15>
Index of Middle English Verse
The Index of Middle English Verse (IMEV) is a bibliographic index of poetry in Middle English.

 Its first print publication, in 1943, was an extension of Carleton Brown's "Register of Middle English Religious & Didactic Verse", augmented by the inclusion
of secular verse.

 This edition, edited by Brown and Rossell Hope Robbins, contained entries for over 4000 Middle English poems in more than 2000 manuscripts.

 In 1965 the index was supplemented by Robbins and John L. Cutler.

 The IMEV is available online through Virginia Polytechnic Institute and State University.
</item 15>

<item 16>
Entente Cordiale (opera)
Entente Cordiale is a comic opera in one act by Ethel Smyth with an English-language libretto by Smyth, who describes the work as "a post-war comedy in one act
(founded on fact)".

 It was first performed by students at the Royal College of Music in London on 22 July 1925.
</item 16>

<item 17>
Herbert Lottman
Herbert Lottman (August 16, 1927, Brooklyn - August 27, 2014, Paris) was an American author who specialized in writing biographies on French subjects.

 An influential biographer, he published 17 biographies, 15 of which were related to French culture, commerce, or politics; including works on Albert Camus,
Colette, Gustave Flaubert, Henri Philippe Pétain, Jules Verne, and the Rothschild banking family of France.

 He wrote that, just before dying, Albert Camus was pledged to marry.

 Camus's estate tried to block his book, partly because of this controversial statement.
</item 17>

<item 18>
Hekmat
Hekmat (Persian: حكمت‎ ‎  –"Wisdom") was the first Persian-language newspaper to be published in Egypt, as well as the first Persian journal to be published in
an Arab country.

 Founded and managed by the Iranian expat Mohammad-Mahdi Tabrizi (died 1914), a physician by profession, it was published from 20 September 1892 until 30 May
1911.

 "Hekmat" carried mostly news, but also feature a variety of articles on political and social issues.

 Despite being published in an "Arab country", it avoided the usage of Arabic terms and compoun words as well as Arabicized forms of non-Arab words throughouts
its texts.
</item 18>

<item 19>
The Henry James Review
The Henry James Review is a triannual peer-reviewed academic journal established in 1979 and is the official publication of the Henry James Society.

 It is dedicated to the scholarly, critical, and theoretical study of the American writer Henry James.

 Each issue focuses on a specific theme of interest and seeks to promote understanding and study of James' contributions.

 The journal is published by the Johns Hopkins University Press and the current editor-in-chief is Susan M. Griffin (University of Louisville).
</item 19>

<item 20>
Villard (imprint)
Villard, also known as Villard Books, is a publishing imprint of Random House, one of the largest publishing companies in the world.

 It was founded in 1983.

 Villard began as an independent imprint of Random House and is currently a sub-imprint of Ballantine Books, itself an imprint of Random House.

 It was named after a Stanford White brownstone mansion on Madison Avenue that was the home of Random House for twenty years.
</item 20>
=== END ITEM id=e4484da1cb32e082 ===

=== ITEM id=2fccfce25d7e851f ===
Gold sentences and facts:
Sentence 0: Robert Suettinger was United States President Bill Clinton's national intelligence officer for East Asia at the National Intelligence Council (NIC) from 1997-1998.
  Fact 0.0: Robert Suettinger was the national intelligence officer for East Asia at the National Intelligence Council (NIC).
  Fact 0.1: Robert Suettinger held the role of national intelligence officer for East Asia for United States President Bill Clinton.
  Fact 0.2: Robert Suettinger held the role from 1997 to 1998.
Sentence 1: William Jefferson Clinton (born William Jefferson Blythe III; August 19, 1946) is an American politician who served as the 42nd President of the United States from 1993 to 2001.
  Fact 1.0: William Jefferson Clinton was born William Jefferson Blythe III.
  Fact 1.1: William Jefferson Clinton was born on August 19, 1946.
  Fact 1.2: William Jefferson Clinton is an American politician.
  Fact 1.3: William Jefferson Clinton served as the 42nd President of the United States.
  Fact 1.4: William Jefferson Clinton served as President from 1993 to 2001.
Sentence 2:  Prior to the presidency, he was the Governor of Arkansas during two separate terms, from 1979 to 1981, and again from 1983 to 1992.
  Fact 2.0: Before the presidency, William Jefferson Clinton was Governor of Arkansas.
  Fact 2.1: William Jefferson Clinton was Governor of Arkansas during two separate terms.
  Fact 2.2: William Jefferson Clinton's first term as Governor of Arkansas was from 1979 to 1981.
  Fact 2.3: William Jefferson Clinton's second term as Governor of Arkansas was from 1983 to 1992.

Retrieved items:
<item 1>
Richard F. Wilson
Richard F. Wilson was selected to be Illinois Wesleyan University's 18th President on April 6, 2004 and took office on July 1, 2004.

 He was inaugurated on April 9, 2005.

 He had spent the previous 26 years at the University of Illinois at Urbana-Champaign, leaving as associate chancellor for development and vice president of the
University of Illinois Foundation.

 Mr. Wilson is a Ph.D. graduate of the University of Michigan.

 Wilson announced his intended retirement from Illinois Wesleyan, to take place around June 2015 or whenever a successor is named and transitioned.
</item 1>

<item 2>
Steven K. Galson
Steven Kenneth Galson (born 1956) is an American public health physician.

 He is currently Senior Vice President for Global Regulatory Affairs at Amgen, the S. California-based innovative global biopharmaceutical company.

 He is also Professor-at-Large at the Keck Graduate Institute for Applied Life Sciences in Clarmont, California.

 He is a retired rear admiral in the United States Public Health Service Commissioned Corps and public health administrator who served as the acting Surgeon
General of the United States from October 1, 2007 – October 1, 2009.

 He served concurrently as acting Assistant Secretary for Health from January 22, 2009 to June 25, 2009, and as the Deputy Director and Director of the Center
for Drug Evaluation and Research (CDER) at the Food and Drug Administration from 2001 to 2007.

 As the Acting Surgeon General, he was the commander of the United States Public Health Service Commissioned Corps and, while serving as the Assistant Secretary
for Health, was the operational head of the Public Health Service.
</item 2>

<item 3>
William Flynn Martin
William Flynn Martin (born October 4, 1950) is an American energy economist, educator and international diplomat.

 Martin served as Special Assistant to President Reagan for National Security Affairs, Executive Secretary of the National Security Council in the West Wing of
the White House and Deputy Secretary of the Department of Energy during the Ronald Reagan administration.

 He was President of the Council of the University for Peace, appointed to the Council by Secretary General of the United Nations Kofi Annan and served as the
Executive Director of the Republican Platform Committee during the re-election bid of George H.W. Bush.

 He has held senior appointments and advisory positions under several Presidents including: Ronald Reagan, George H.W. Bush and George W. Bush.
</item 3>

<item 4>
Wayne W. Lambert
The Brigadier General retired from the US Air Force in 1989.

 Lambert also holds an MBA from Chapman College (’76).

 In retirement, Lambert publicly supported U.S. presidential candidate Mitt Romney and U.S. vice presidential candidate Paul Ryan in the 2012 general election.
</item 4>

<item 5>
Wayne W. Lambert
Wayne W. Lambert (born 1936) was an Air force Brigadier General (United States).

 He attended the United States Military Academy at West Point, New York, after already having served a year in the US Army.

 Lambert graduated from the Academy in 1959 and was commissioned a 2nd Lieutenant in the USAF that same year.

 He trained as a bomber pilot, receiving his Aviator badge in 1960.

 He has logged over 5,800 flying hours with the US Air Force.

 A seasoned combat veteran, Lambert flew over 225 combat missions in South East Asia as a B-52 crew member.

 He was awarded the Distinguished Flying Cross (United States) and received 10 awards of the Air Medal for his service during the Vietnamese War.

 After serving in a succession of lesser command positions, Lambert was promoted to the rank of Brigadier General in 1983, assuming command of the former
Strategic Air Command’s 7th Air Division, headquartered then at Ramstein Air Base in West Germany, and overseeing SAC operations throughout the European
theater.

 The Brigadier General retired from the US Air Force in 1989.
</item 5>

<item 6>
Susan Combs
Susan Combs (born February 26, 1945) is a Republican politician from the U.S. state of Texas, who served from 2007 to 2015 as the state's Comptroller of Public
Accounts.

 Prior to her tenure as Comptroller, Combs had served two terms as Commissioner of the Texas Department of Agriculture from 1999–2007, taking the reins as the
first woman elected to that office in 1998.

 Combs also served two terms in the Texas House of Representatives.

 On July 10, 2017, Combs was nominated by U.S. President Donald Trump to be the Assistant Secretary of the Interior for Policy, Management and Budget.
</item 6>

<item 7>
National Intelligence Board
The National Intelligence Board (formerly the National Foreign Intelligence Board) is a body of senior U.S. intelligence community leaders led by the Director
of National Intelligence (DNI).

 The Board is tasked with reviewing and approving National Intelligence Estimates (NIEs).
</item 7>

<item 8>
Wendell Anderson
Wendell Richard "Wendy" Anderson (February 1, 1933 – July 17, 2016) was an American politician and the 33rd governor of Minnesota, serving from January 4, 1971,
to December 29, 1976.

 In late 1976, he resigned as governor in order to be appointed to the U.S. Senate after Senator Walter Mondale was elected Vice President of the United States.

 Anderson served in the Senate from December 30, 1976, to December 29, 1978 (after losing the 1978 Senate election to Rudy Boschwitz, he resigned a few days
before the end of his term to give Boschwitz seniority).
</item 8>

<item 9>
George G. Finch
Maj. Gen. George G. Finch became the Senior Leader of the US Air National Guard; (Chief of the Air Division National Guard Bureau) (1948-1950) In June 1953 it
was reported that Gen. Mark W. Clark would retire and be replaced by Maj. Gen George G. Finch on the UN command delegation to the Korean armistice talks George
G. Finch, born April 11, 1902 in Dade City, Florida, is considered one of the pioneers in United States aviation history.

 He began his military career during World War 1, enlisting in the Aviation Section of the Army's Signal Corps in 1918.

 He remained in the Reserve Corps after the war, and in 1926, became Commander, 27th Pursuit Squadron, 1st Pursuit Group.

 In 1940, Georgia Governor Ed Rivers commissioned him to form the first flying unit of the Georgia Air National Guard.

 The unit was mobilized into the U.S. Army in September, 1941, with Major Finch as commander.
</item 9>

<item 10>
Otto Reich
Otto Juan Reich (born October 16, 1945), is an American former senior official in the administrations of Presidents Ronald Reagan, George H. W. Bush, and George
W. Bush.

 Among other positions held, he has been the President's Special Envoy for the Western Hemisphere; Assistant Secretary of State for Western Hemisphere Affairs;
United States Ambassador to Venezuela; and Assistant Administrator of the US Agency for International Development, a recess appointment.

 In 2003, Bush appointed him US Special Envoy to the Western Hemisphere.

 Since leaving the White House in 2004, he has headed his own international consulting firm, Otto Reich Associates, LLC, based in Washington, D.C..
</item 10>

<item 11>
Bill Clinton
William Jefferson Clinton (born William Jefferson Blythe III; August 19, 1946) is an American politician who served as the 42nd President of the United States
from 1993 to 2001.

 Prior to the presidency, he was the Governor of Arkansas during two separate terms, from 1979 to 1981, and again from 1983 to 1992.

 Before that, he served as Arkansas attorney general, from 1977 to 1979.

 A member of the Democratic Party, Clinton was ideologically a New Democrat and many of his policies reflected a centrist "Third Way" political philosophy.
</item 11>

<item 12>
Director of the Defense Intelligence Agency
The Director of the Defense Intelligence Agency is an intelligence officer who, upon nomination by the President and confirmation by the Senate, serves as the
nation's highest-ranking military intelligence officer.

 As the chief of the Defense Intelligence Agency, the Director is the primary intelligence adviser to the Secretary of Defense and the Chairman of the Joint
Chiefs of Staff and also answers to the Director of National Intelligence through the civilian Under Secretary of Defense for Intelligence.

 The Director is also the Commander of the Joint Functional Component Command for Intelligence, Surveillance and Reconnaissance, a subordinate command of United
States Strategic Command.

 Additionally, he chairs the Military Intelligence Board, which coordinates activities of the entire defense intelligence community.
</item 12>

<item 13>
Robert Suettinger
Robert Suettinger was United States President Bill Clinton's national intelligence officer for East Asia at the National Intelligence Council (NIC) from
1997-1998.

 While there, Suettinger oversaw the preparation of national intelligence estimates for the director of the Central Intelligence Agency.

 His areas of specialty included the People's Republic of China and the North Korean nuclear weapons program.

 After working in the Clinton administration, Suettinger has been a senior analyst for the Brookings Institution where he wrote the book "Beyond Tiananmen – The
Politics of U.S.-China Relations, 1989-2000".

 He also is a senior advisor at The Stimson Center.
</item 13>

<item 14>
Eugene Little Coyote
Eugene Little Coyote was the president of the Northern Cheyenne Indian Reservation from 2004 to 2007.

 He was elected in November 2004, defeating the incumbent president, Geri Small.

 However, after a conflict with reservation vice president Rick Wolfname that began in July 2007 escalated, the Northern Cheyenne tribal council declared that
it would oust Little Coyote as the tribe's president.

 Little Coyote was forcibly removed from office and arrested for trespassing in the tribal office building on December 28, 2007.

 It is worth noting that the move by the tribal council to remove Little Coyote from office was deemed unconstitutional and void by the Northern Cheyenne
Constitutional Court.

 The Constitutional Court was however overruled by Bureau of Indian Affairs' regional director Ed Parisian, and later the Assistant Secretary of Indian Affairs
Carl J. Artman.

 Their involvement in this matter set a historical precedence of the BIA directly meddling with tribal governments.
</item 14>

<item 15>
George G. Finch
Army in September, 1941, with Major Finch as commander.

 After World War II, he was a leading critic of efforts to eliminate the air arm of the National Guard during peacetime.

 General Finch gained the respect and admiration of Air National Guardsmen throughout the nation with his steadfast support and successful efforts to preserve
the Air Guard.

 He became the first Chief of the Air Force Division of the National Guard Bureau in 1948.

 Under his leadership, the Air National Guard built to combat readiness and was among the first components called into service after the outbreak of the Korean
War.

 As a result of General Finch's vision and perseverance, 45,000 highly trained officers and airmen of 22 wings and 65 squadrons gave the Air Force the strength
it needed in the early, critical phases of the Communist drive down the Korean peninsula.General Finch served as the senior Air Force member of the United
Nations negotiating team at the peace talks at Panmunjom, Korea, and received the Legion of Merit for outstanding service in 1955; General Finch assumed command
of Fourteenth Air Force, Robins AFB, Georgia, becoming the nation's first Air National Guardsman to head a numbered air force.
</item 15>

<item 16>
Mark E. Mitchell
Mark E. Mitchell is the current Acting Assistant Secretary of Defense for Special Operations and Low-Intensity Conflict of the United States Department of
Defense.

 A retired Colonel, Mitchell was the first member of the United States Army to be awarded the Distinguished Service Cross during the War in Afghanistan and was
the first to receive the award since the Vietnam War.

 In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
</item 16>

<item 17>
James A. Winnefeld Jr.
James Alexander "Sandy" Winnefeld Jr. (born April 24, 1956) is a retired(On Special Mission in Afghanistan).

 United States Navy admiral who served as the ninth Vice Chairman of the Joint Chiefs of Staff from August 4, 2011 to July 31, 2015.

 He previously served as the fourth Commander, U.S. Northern Command (USNORTHCOM) and the 21st Commander, North American Aerospace Defense Command (NORAD) from
May 19, 2010 to August 3, 2011.

 Prior to that, Winnefeld served as Director for Strategic Plans and Policy, The Joint Staff which he concurrently served as the Senior Member, U.S. Delegation
to the U.N. Military Staff Committee.

 His other operational commands include serving as the Commander, U.S. Sixth Fleet and Commander, Allied Joint Command Lisbon.

 As the Vice Chairman of the Joint Chiefs of Staff, Winnefeld was the second highest-ranking officer in the United States Armed Forces, second only to the
Chairman of the Joint Chiefs of Staff.

 In 2015, he retired from the Navy after over 37 years of service.
</item 17>

<item 18>
Lawrence Eagleburger
Lawrence Sidney Eagleburger (August 1, 1930 – June 4, 2011) was an American statesman and career diplomat, who served briefly as the Secretary of State under
President George H. W. Bush.

 Previously, he had served in lesser capacities under Presidents Richard Nixon, Jimmy Carter, and Ronald Reagan, and as Deputy Secretary of State under George
H. W. Bush.
</item 18>

<item 19>
Chesley Sullenberger
Chesley Burnett "Sully" Sullenberger III (born 1951) is an American retired airline captain celebrated for the January 15, 2009 water landing of US Airways
Flight 1549 in the Hudson River off Manhattan after the plane was disabled by striking a flock of Canada geese immediately after takeoff; all 155 people aboard
survived.

 Sullenberger is an international speaker on airline safety and has helped develop new protocols for airline safety.

 He served as the co-chairman, along with First Officer Jeffrey Skiles, of the EAA's Young Eagles youth introduction-to-aviation program from 2009 to 2013.

 He retired from US Airways after 30 years as a commercial pilot on March 3, 2010.

 In May of the following year, Sullenberger was hired by CBS News as an Aviation and Safety Expert.
</item 19>

<item 20>
Henry Smith Lane
Henry Smith Lane (February 24, 1811 – June 19, 1881) was a United States Representative, Senator, and the 13th Governor of Indiana; he was by design the
shortest-serving Governor of Indiana, having made plans to resign the office should his party take control of the Indiana General Assembly and elect him to the
United States Senate.

 He held that office for only two days, and was known for his opposition to slavery.

 A Whig until the party collapsed, he supported compromise with the south.

 He became an early leader in the Republican Party starting in 1856 serving as the president of the first party convention, delivering its keynote address, and
was influential in the nomination of Abraham Lincoln.

 With the repeal of the Missouri Compromise, he became a full-fledged
</item 20>
=== END ITEM id=2fccfce25d7e851f ===

=== ITEM id=211281b51b597acd ===
Gold sentences and facts:
Sentence 0: The story of Shakespeare 's Hamlet was derived from the legend of Amleth , preserved by 13th - century chronicler Saxo Grammaticus in his Gesta Danorum , as subsequently retold by the 16th - century scholar François de Belleforest . Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur - Hamlet , though some scholars believe he himself wrote the Ur - Hamlet , later revising it to create the version of Hamlet we now have . He almost certainly wrote his version of the title role for his fellow actor , Richard Burbage , the leading tragedian of Shakespeare 's time . In the 400 years since its inception , the role has been performed by numerous highly acclaimed actors in each successive century .
  Fact 0.0: The story of Shakespeare's Hamlet was derived from the legend of Amleth.
  Fact 0.1: The legend of Amleth was preserved by the 13th-century chronicler Saxo Grammaticus in his Gesta Danorum.
  Fact 0.2: The legend of Amleth was subsequently retold by the 16th-century scholar François de Belleforest.
  Fact 0.3: Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur-Hamlet.
  Fact 0.4: Some scholars believe Shakespeare himself wrote the Ur-Hamlet and later revised it to create the version of Hamlet we have today.
  Fact 0.5: Shakespeare almost certainly wrote his version of the title role for his fellow actor Richard Burbage.
  Fact 0.6: Richard Burbage was the leading tragedian of Shakespeare's time.
  Fact 0.7: In the 400 years since the role of Hamlet was created, it has been performed by numerous highly acclaimed actors.
  Fact 0.8: The role of Hamlet has been performed by highly acclaimed actors in each successive century for 400 years.

Retrieved items:
<item 1>
Hamlet
Jenkins suggests that any personal satire may be found in the name `` Polonius '' , which might point to a Polish or Polonian connection . G.R. Hibbard
hypothesised that differences in names ( Corambis / Polonius : Montano / Raynoldo ) between the First Quarto and other editions might reflect a desire not to
offend scholars at Oxford University . Date ( edit ) John Barrymore as Hamlet ( 1922 ) `` Any dating of Hamlet must be tentative '' , cautions the New Cambridge
editor , Phillip Edwards . The earliest date estimate relies on Hamlet 's frequent allusions to Shakespeare 's Julius Caesar , itself dated to mid-1599 . The
latest date estimate is based on an entry , of 26 July 1602 , in the Register of the Stationers ' Company , indicating that Hamlet was `` latelie Acted by the
Lo : Chamberleyne his servantes '' . In 1598 , Francis Meres published his Palladis Tamia , a survey of English literature from Chaucer to its present day ,
within which twelve of Shakespeare 's plays are named .
</item 1>

<item 2>
Hamlet
Hamlet is not among them , suggesting that it had not yet been written . As Hamlet was very popular , Bernard Lott , the series editor of New Swan , believes it
`` unlikely that he ( Meres ) would have overlooked ... so significant a piece '' . The phrase `` little eyases '' in the First Folio ( F1 ) may allude to the
Children of the Chapel , whose popularity in London forced the Globe company into provincial touring . This became known as the War of the Theatres , and
supports a 1601 dating . Katherine Duncan - Jones accepts a 1600 -- 1 attribution for the date Hamlet was written , but notes that the Lord Chamberlain 's Men ,
playing Hamlet in the 3000 - capacity Globe , were unlikely to be put to any disadvantage by an audience of `` barely one hundred '' for the Children of the
Chapel 's equivalent play , Antonio 's Revenge ; she believes that Shakespeare , confident in the superiority of his own work , was making a playful and
charitable allusion to his friend John Marston 's very similar piece .
</item 2>

<item 3>
Hamlet
Jump up ^ MacCary suggests 1599 or 1600 ; James Shapiro offers late 1600 or early 1601 ; Wells and Taylor suggest that the play was written in 1600 and revised
later ; the New Cambridge editor settles on mid-1601 ; the New Swan Shakespeare Advanced Series editor agrees with 1601 ; Thompson and Taylor , tentatively ( ``
according to whether one is the more persuaded by Jenkins or by Honigmann '' ) suggest a terminus ad quem of either Spring 1601 or sometime in 1600 . Jump up ^
The whole conversation between Rozencrantz , Guildenstern and Hamlet concerning the touring players ' departure from the city is at Hamlet F1 2.2. 324 -- 360 .
Jump up ^ The Arden Shakespeare third series published Q2 , with appendices , in their first volume , and the F1 and Q1 texts in their second volume . The RSC
Shakespeare is the F1 text with additional Q2 passages in an appendix . The New Cambridge Shakespeare series has begun to publish separate volumes for the
separate quarto versions that exist of Shakespeare 's plays .
</item 3>

<item 4>
Hamlet
Sam Waterston later played the role himself at the Delacorte for the New York Shakespeare Festival , and the show transferred to the Vivian Beaumont Theatre in
1975 ( Stephen Lang played Bernardo and other roles ) . Stephen Lang 's Hamlet for the Roundabout Theatre Company in 1992 received mixed reviews and ran for
sixty - one performances . David Warner played the role with the Royal Shakespeare Theatre in 1965 . William Hurt ( at Circle Rep Off - Broadway , memorably
performing `` To Be Or Not to Be '' while lying on the floor ) , Jon Voight at Rutgers , and Christopher Walken ( fiercely ) at Stratford CT have all played the
role , as has Diane Venora at the Public Theatre . Off Broadway , the Riverside Shakespeare Company mounted an uncut first folio Hamlet in 1978 at Columbia
University , with a playing time of under three hours . In fact , Hamlet is the most produced Shakespeare play in New York theatre history , with sixty - four
recorded productions on Broadway , and an untold number Off Broadway .
</item 4>

<item 5>
Hamlet
The Birth of Merlin Cardenio * Double Falsehood Edmund Ironside Fair Em Locrine The London Prodigal Love 's Labour 's Won The Merry Devil of Edmonton Mucedorus
The Puritan The Second Maiden 's Tragedy Sejanus His Fall Sir John Oldcastle Sir Thomas More * The Spanish Tragedy Thomas Lord Cromwell Thomas of Woodstock
Vortigern and Rowena A Yorkshire Tragedy Poems The Passionate Pilgrim To the Queen Life and works Birthplace and childhood home Bibliography Complete Works of
William Shakespeare Translations Early editions Editors English Renaissance theatre Globe Theatre Handwriting Lord Chamberlain 's Men / King 's Men The Theatre
Curtain Theatre New Place Portraits Religious views Sexuality Spelling of his name Stratford - upon - Avon Style Legacy Attribution studies Authorship question
Influence Memorials Screen adaptations Shakespeare Birthplace Trust Folger Shakespeare Library Shakespeare Quarterly Shakespeare 's Globe ( replica ) Bardolatry
Titles of works taken from Shakespeare Family Anne Hathaway ( wife ) Susanna Hall ( daughter ) Hamnet Shakespeare ( son ) Judith Quiney ( daughter ) Elizabeth
Barnard ( granddaughter ) John Shakespeare ( father ) Mary Arden ( mother ) Gilbert Shakespeare ( brother ) Joan Shakespeare ( sister ) Edmund
</item 5>

<item 6>
Hamlet
He is dethroned by the spectre of an actor , and we shall never be able to keep the usurper out of our dreams . Maurice Maeterlinck in La Jeune Belgique ( 1890
) . Shakespeare 's day to the Interregnum ( edit ) Shakespeare almost certainly wrote the role of Hamlet for Richard Burbage . He was the chief tragedian of the
Lord Chamberlain 's Men , with a capacious memory for lines and a wide emotional range . Judging by the number of reprints , Hamlet appears to have been
Shakespeare 's fourth most popular play during his lifetime -- only Henry IV Part 1 , Richard III and Pericles eclipsed it . Shakespeare provides no clear
indication of when his play is set ; however , as Elizabethan actors performed at the Globe in contemporary dress on minimal sets , this would not have affected
the staging . Firm evidence for specific early performances of the play is scant .
</item 6>

<item 7>
Hamlet
ISBN 978 - 0 - 521 - 60580 - 9 . Hortmann , Wilhelm ( 2002 ) . `` Shakespeare on the Political Stage in the Twentieth Century '' . In Wells , Stanley ; Stanton
, Sarah . The Cambridge Companion to Shakespeare on Stage . Cambridge Companions to Literature . Cambridge : Cambridge University Press . pp. 212 -- 29 . ISBN 0
- 521 - 79711 - X . Howard , Jean E. ( 2003 ) . `` Feminist Criticism '' . In Wells , Stanley ; Orlin , Lena . Shakespeare : An Oxford Guide . Oxford Guides .
Oxford : Oxford University Press . ISBN 0 - 19 - 924522 - 3 . Innes , Christopher ( 1983 ) . Edward Gordon Craig . Directors in Perspective . Cambridge :
Cambridge University Press . ISBN 0 - 521 - 27383 - 8 . Itzkoff , Dave ( 30 June 2009 ) . `` Donmar Warehouse 's ' Hamlet ' Coming to Broadway With Jude Law ''
.
</item 7>

<item 8>
Hamlet
London , 1776 The play was revived early in the Restoration . When the existing stock of pre-civil war plays was divided between the two newly created patent
theatre companies , Hamlet was the only Shakespearean favourite that Sir William Davenant 's Duke 's Company secured . It became the first of Shakespeare 's
plays to be presented with movable flats painted with generic scenery behind the proscenium arch of Lincoln 's Inn Fields Theatre . This new stage convention
highlighted the frequency with which Shakespeare shifts dramatic location , encouraging the recurrent criticism of his failure to maintain unity of place . In
the title role , Davenant cast Thomas Betterton , who continued to play the Dane until he was 74 . David Garrick at Drury Lane produced a version that adapted
Shakespeare heavily ; he declared : `` I had sworn I would not leave the stage till I had rescued that noble play from all the rubbish of the fifth act . I have
brought it forth without the grave - digger 's trick , Osrick , & the fencing match '' . The first actor known to have played Hamlet in North America is Lewis
Hallam . Jr.
</item 8>

<item 9>
Hamlet
Laurence Olivier 's 1948 moody black - and - white Hamlet won Best Picture and Best Actor Oscars , and is still , as of 2017 , the only Shakespeare film to have
done so . His interpretation stressed the Oedipal overtones of the play , and cast 28 - year - old Eileen Herlie as Hamlet 's mother , opposite himself , at 41
, as Hamlet . In 1953 , actor Jack Manning performed the play in 15 - minute segments over two weeks in the short - lived late night DuMont series Monodrama
Theater . New York Times TV critic Jack Gould praised Manning 's performance as Hamlet . Renowned Shakespearean actor - directors Sir John Gielgud , Sir
Laurence Olivier and Sir Kenneth Branagh consider the definitive rendition of the play to be the 1964 Soviet film Gamlet ( Russian : Гамлет ) based on a
translation by Boris Pasternak and directed by Grigori Kozintsev , with a score by Dmitri Shostakovich . Innokenty Smoktunovsky was cast in the role of Hamlet .
</item 9>

<item 10>
Hamlet
It was immortalised both on record and on a film that played in US theatres for a week in 1964 as well as being the subject of books written by cast members
William Redfield and Richard L. Sterne . Other New York portrayals of Hamlet of note include that of Ralph Fiennes 's in 1995 ( for which he won the Tony Award
for Best Actor ) -- which ran , from first preview to closing night , a total of one hundred performances . About the Fiennes Hamlet Vincent Canby wrote in The
New York Times that it was `` ... not one for literary sleuths and Shakespeare scholars . It respects the play , but it does n't provide any new material for
arcane debates on what it all means . Instead it 's an intelligent , beautifully read ... '' Stacy Keach played the role with an all - star cast at Joseph Papp
's Delacorte Theatre in the early 70s , with Colleen Dewhurst 's Gertrude , James Earl Jones 's King , Barnard Hughes 's Polonius , Sam Waterston 's Laertes and
Raúl Juliá 's Osric .
</item 10>

<item 11>
Hamlet
Hamlet - wikipedia Hamlet Jump to : navigation , search This article is about the play by William Shakespeare . For other uses , see Hamlet ( disambiguation ) .
The American actor Edwin Booth as Hamlet , ca . 1870 The Tragedy of Hamlet , Prince of Denmark , often shortened to Hamlet ( / ˈhæmlɪt / ) , is a tragedy
written by William Shakespeare at an uncertain date between 1599 and 1602 . Set in Denmark , the play dramatises the revenge Prince Hamlet is called to wreak
upon his uncle , Claudius , by the ghost of Hamlet 's father , King Hamlet . Claudius had murdered his own brother and seized the throne , also marrying his
deceased brother 's widow . Hamlet is Shakespeare 's longest play , and is considered among the most powerful and influential works of world literature , with a
story capable of `` seemingly endless retelling and adaptation by others '' .
</item 11>

<item 12>
Hamlet
Firm evidence for specific early performances of the play is scant . What is known is that the crew of the ship Red Dragon , anchored off Sierra Leone ,
performed Hamlet in September 1607 ; that the play toured in Germany within five years of Shakespeare 's death ; and that it was performed before James I in
1619 and Charles I in 1637 . Oxford editor George Hibbard argues that , since the contemporary literature contains many allusions and references to Hamlet (
only Falstaff is mentioned more , from Shakespeare ) , the play was surely performed with a frequency that the historical record misses . All theatres were
closed down by the Puritan government during the Interregnum . Even during this time , however , playlets known as drolls were often performed illegally ,
including one called The Grave - Makers based on Act 5 , Scene 1 of Hamlet . Restoration and 18th century ( edit ) Title page and frontispiece for Hamlet ,
Prince of Denmark : A Tragedy . As it is now acted at the Theatres - Royal in Drury - Lane and Covent - Garden . London , 1776 The play was revived early in the
Restoration .
</item 12>

<item 13>
Hamlet
Hamlet continues to be staged regularly , with actors such as Simon Russell Beale , Ben Whishaw , David Tennant , Angela Winkler , Samuel West , Christopher
Eccleston , Maxine Peake , Rory Kinnear , Oscar Isaac , Christian Camargo , Andrew Scott , Paapa Essiedu and Michael Urie performing the lead role . In May 2009
, Hamlet opened with Jude Law in the title role at the Donmar Warehouse West End season at Wyndham 's Theatre . The production officially opened on 3 June and
ran through 22 August 2009 . A further production of the play ran at Elsinore Castle in Denmark from 25 -- 30 August 2009 . The Jude Law Hamlet then moved to
Broadway , and ran for 12 weeks at the Broadhurst Theatre in New York . In 2013 , American actor Paul Giamatti won critical acclaim for his performance on stage
in the title role of Hamlet , performed in modern dress , at the Yale Repertory Theater , at Yale University in New Haven , Connecticut .
</item 13>

<item 14>
Hamlet
Jump up ^ The `` Closet Scene '' is Hamlet 3.4 . Jump up ^ `` There is a recent ' Be kind to Gertrude ' fashion among some feminist critics ... '' Jump up ^
Hamlet has 208 quotations in The Oxford Dictionary of Quotations ; it takes up 10 of 85 pages dedicated to Shakespeare in the 1986 Bartlett 's Familiar
Quotations ( 14th ed. 1968 ) . For examples of lists of the greatest books , see Harvard Classics , Great Books , Great Books of the Western World , Harold
Bloom 's The Western Canon , St. John 's College reading list , and Columbia College Core Curriculum . Jump up ^ Hattaway asserts that `` Richard Burbage ...
played Hieronimo and also Richard III but then was the first Hamlet , Lear , and Othello '' and Thomson argues that the identity of Hamlet as Burbage is built
into the dramaturgy of several moments of the play : `` we will profoundly misjudge the position if we do not recognise that , whilst this is Hamlet talking
about the groundlings , it is also Burbage talking to the groundlings '' .
</item 14>

<item 15>
Hamlet
In stark contrast to earlier opulence , William Poel 's 1881 production of the Q1 text was an early attempt at reconstructing the Elizabethan theatre 's
austerity ; his only backdrop was a set of red curtains . Sarah Bernhardt played the prince in her popular 1899 London production . In contrast to the ``
effeminate '' view of the central character that usually accompanied a female casting , she described her character as `` manly and resolute , but nonetheless
thoughtful ... ( he ) thinks before he acts , a trait indicative of great strength and great spiritual power '' . In France , Charles Kemble initiated an
enthusiasm for Shakespeare ; and leading members of the Romantic movement such as Victor Hugo and Alexandre Dumas saw his 1827 Paris performance of Hamlet ,
particularly admiring the madness of Harriet Smithson 's Ophelia . In Germany , Hamlet had become so assimilated by the mid-19th century that Ferdinand
Freiligrath declared that `` Germany is Hamlet '' . From the 1850s , the Parsi theatre tradition in India transformed Hamlet into folk performances , with
dozens of songs added .
</item 15>

<item 16>
Hamlet
( father ) Mary Arden ( mother ) Gilbert Shakespeare ( brother ) Joan Shakespeare ( sister ) Edmund Shakespeare ( brother ) Richard Shakespeare ( grandfather )
John Hall ( son - in - law ) Thomas Quiney ( son - in - law ) Thomas Nash ( grandson - in - law ) * Shakespeare and other authors Lost William Shakespeare 's
Hamlet Characters Hamlet Claudius Gertrude Ghost Polonius Laertes Ophelia Horatio Rosencrantz and Guildenstern Fortinbras The Gravediggers Yorick Soliloquies ``
To be , or not to be '' `` Mortal coil '' `` What a piece of work is a man '' `` Speak the speech '' Words and phrases `` The lady doth protest too much ,
methinks '' `` Thy name is '' `` Primrose path '' Terminology Dumbshow Induction Quiddity Substitution Sources Criticism Legend of Hamlet The Spanish Tragedy Ur
- Hamlet Critical approaches Bibliographies Horwendill Saxo Grammaticus House of Gonzaga Damon and Pythias Influence Common phrases from Hamlet Hamlet in
popular culture References to Ophelia Language of flowers Human skull symbolism Performances Moscow Art Theatre ( 1911 -- 1912 )
</item 16>

<item 17>
Hamlet
Booth played Hamlet for 100 nights in the 1864 / 5 season at The Winter Garden Theatre , inaugurating the era of long - run Shakespeare in America . In the
United Kingdom , the actor - managers of the Victorian era ( including Kean , Samuel Phelps , Macready , and Henry Irving ) staged Shakespeare in a grand manner
, with elaborate scenery and costumes . The tendency of actor - managers to emphasise the importance of their own central character did not always meet with the
critics ' approval . George Bernard Shaw 's praise for Johnston Forbes - Robertson 's performance contains a sideswipe at Irving : `` The story of the play was
perfectly intelligible , and quite took the attention of the audience off the principal actor at moments . What is the Lyceum coming to ? '' In London , Edmund
Kean was the first Hamlet to abandon the regal finery usually associated with the role in favour of a plain costume , and he is said to have surprised his
audience by playing Hamlet as serious and introspective .
</item 17>

<item 18>
Hamlet
It was probably one of Shakespeare 's most popular works during his lifetime , and still ranks among his most performed , topping the performance list of the
Royal Shakespeare Company and its predecessors in Stratford - upon - Avon since 1879 . It has inspired many other writers -- from Johann Wolfgang von Goethe and
Charles Dickens to James Joyce and Iris Murdoch -- and has been described as `` the world 's most filmed story after Cinderella '' . The story of Shakespeare 's
Hamlet was derived from the legend of Amleth , preserved by 13th - century chronicler Saxo Grammaticus in his Gesta Danorum , as subsequently retold by the 16th
- century scholar François de Belleforest . Shakespeare may also have drawn on an earlier Elizabethan play known today as the Ur - Hamlet , though some scholars
believe he himself wrote the Ur - Hamlet , later revising it to create the version of Hamlet we now have . He almost certainly wrote his version of the title
role for his fellow actor , Richard Burbage , the leading tragedian of Shakespeare 's time .
</item 18>

<item 19>
Hamlet
William Shakespeare Plays Tragedies Antony and Cleopatra Coriolanus Hamlet Julius Caesar King Lear Macbeth Othello Romeo and Juliet Timon of Athens Titus
Andronicus Troilus and Cressida Comedies All 's Well That Ends Well As You Like It The Comedy of Errors Cymbeline Love 's Labour 's Lost Measure for Measure The
Merchant of Venice The Merry Wives of Windsor A Midsummer Night 's Dream Much Ado About Nothing Pericles , Prince of Tyre * The Taming of the Shrew The Tempest
Twelfth Night The Two Gentlemen of Verona The Two Noble Kinsmen * The Winter 's Tale Histories King John Edward III * Richard II Henry IV Henry V Henry VI 1 *
Richard III Henry VIII * See also Problem plays Late romances Characters A -- K L -- Z Ghost character Chronology Performances Settings Quarto publications
First Folio Second Folio Poems Shakespeare 's sonnets comparison to Petrarch A Lover 's Complaint The Phoenix and the Turtle The Rape of Lucrece Venus and
Adonis Apocrypha Plays Arden of Faversham The Birth of Merlin Cardenio * Double Falsehood Edmund Ironside Fair Em Locrine The London
</item 19>

<item 20>
Hamlet
Jr. , in the American Company 's production in Philadelphia in 1759 . David Garrick 's iconic hand gesture expresses Hamlet 's shock at the first sight of the
ghost ( artist : unknown ) . John Philip Kemble made his Drury Lane debut as Hamlet in 1783 . His performance was said to be 20 minutes longer than anyone else
's , and his lengthy pauses provoked the suggestion by Richard Brinsley Sheridan that `` music should be played between the words '' . Sarah Siddons was the
first actress known to play Hamlet ; many women have since played him as a breeches role , to great acclaim . In 1748 , Alexander Sumarokov wrote a Russian
adaptation that focused on Prince Hamlet as the embodiment of an opposition to Claudius 's tyranny -- a treatment that would recur in Eastern European versions
into the 20th century . In the years following America 's independence , Thomas Apthorpe Cooper , the young nation 's leading tragedian , performed Hamlet among
other plays at the Chestnut Street Theatre in Philadelphia , and at the Park Theatre in New York .
</item 20>
=== END ITEM id=211281b51b597acd ===
