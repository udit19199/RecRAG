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

=== ITEM id=26ec4de5eb173b35 ===
Gold sentences and facts:
Sentence 0: A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.
  Fact 0.0: A Summer in the Cage is a documentary film.
  Fact 0.1: A Summer in the Cage was released in 2007.
  Fact 0.2: A Summer in the Cage is about a man's experiences with bipolar disorder.
Sentence 1: American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.
  Fact 1.0: American Hardcore: The History of American Punk Rock 1980-1986 is a documentary.
  Fact 1.1: American Hardcore: The History of American Punk Rock 1980-1986 was directed by Paul Rachman.
  Fact 1.2: American Hardcore: The History of American Punk Rock 1980-1986 was written by Steven Blush.

Retrieved items:
<item 1>
A Summer in the Cage
A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.

 The film follows the filmmaker's friend Sam and features an interview with mental health scholar Kay Redfield Jamison.

 It was directed by Benjamin Selkow.

 The documentary debuted on the Sundance Channel in 2007.
</item 1>

<item 2>
Cool and the Crazy
Cool and the Crazy is a 1994 American drama film written and directed by Ralph Bakshi and starring Jared Leto and Alicia Silverstone.

 The story revolves around an unhappily married couple in the late 1950s who both lead separate affairs.

 The film was Bakshi's first feature-length live-action film, being primarily known as a director of animated films which heavily utilize live-action sequences,
such as "Fritz the Cat", "Heavy Traffic", "Wizards", "American Pop" and "The Lord of the Rings".
</item 2>

<item 3>
Hardcore (1979 film)
Hardcore is a 1979 American crime drama film written and directed by Paul Schrader and starring George C. Scott, Peter Boyle and Season Hubley.

 The story concerns a father searching for his daughter, who has vanished only to appear in a pornographic film.

 Writer-director Schrader had previously written the screenplay for Martin Scorsese's "Taxi Driver", and both films share a theme of exploring an unseen
subculture.
</item 3>

<item 4>
Tender Fictions
Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.

 It is the second of a trilogy of documentary films that includes "Nitrate Kisses" and "History Lessons".

 Together, the three films are sometimes known as the "History trilogy".

 "Tender Fictions" details Hammer's life and her attempts to "construct" a self.

 The film was nominated for a prize at the 1996 Sundance Film Festival.
</item 4>

<item 5>
Full Metal Jacket
Full Metal Jacket is a 1987 British-American war film directed and produced by Stanley Kubrick.

 The screenplay by Kubrick, Michael Herr, and Gustav Hasford was based on Hasford's novel "The Short-Timers" (1979).

 Its storyline follows a platoon of U.S. Marines through their training, primarily focusing on two privates, Joker and Pyle, who struggle to get through camp
under their foul-mouthed drill instructor, Gunnery Sergeant Hartman, and the experiences of two of the platoon's Marines in the Tet Offensive during the Vietnam
War.

 The film's title refers to the full metal jacket bullet used by soldiers.

 The film was released in the United States on June 26, 1987.
</item 5>

<item 6>
Hellfest (American music festival)
Hellfest was an American hardcore punk festival.

 Named for the intense summer heat at the show, the festival originally began featuring hardcore bands before crossing into several genres later on.

 Hellfest was known for its fan-friendly atmosphere, (including a lack of barriers, providing easy access to the stage for stage diving) and for its high
social-awareness, focusing on such causes as animal rights, with many attendees following the straight edge and/or vegan lifestyle.

 It continued as an annual event until it was cancelled in 2005.

 After its cancellation less than thirty-six hours before doors were scheduled to open on the festival's ninth year, some fans, unhappy with the inadequate
processing of refunds, filed small claims court lawsuits against promoter Keith Allen.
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
Heavy Traffic
Heavy Traffic is a 1973 American adult animated comedy-drama film written and directed by Ralph Bakshi.

 The film, which begins, ends, and occasionally combines with live-action, explores the often surreal fantasies of a young New York cartoonist named Michael
Corleone, using pinball imagery as a metaphor for inner-city life.

 "Heavy Traffic" was Bakshi and producer Steve Krantz's follow-up to the film "Fritz the Cat".

 Though producer Krantz made varied attempts to produce an R-rated film, "Heavy Traffic" was given an X rating by the MPAA.

 The film received positive reviews and is widely considered to be Bakshi's biggest critical success.
</item 8>

<item 9>
Anatomy (film)
Anatomy (German: "Anatomie" ) is a 2000 German horror film written and directed by Stefan Ruzowitzky that stars Franka Potente.

 A sequel, "Anatomy 2" ("Anatomie 2") was released in 2003.

 The film was a box-office success in Germany, and Columbia Pictures released the film's English-dubbed version in the United States theatrically.
</item 9>

<item 10>
Actuality film
The actuality film is a non-fiction film genre that, like the documentary film, uses footage of real events, places, and things, yet unlike the documentary is
not structured into a larger argument, picture of the phenomenon or coherent whole.

 In practice, actuality films preceded the emergence of the documentary.

 During the era of early cinema, actualities—usually lasting no more than a minute or two and usually assembled together into a program by an exhibitor—were
just as popular and prominent as their fictional counterparts.

 The line between "fact" and "fiction" was not so sharply drawn in early cinema as it would become after the documentary came to serve as the predominant
non-fiction filmmaking form.

 An actuality film is not like a newspaper article so much as it is like the still photograph that is published along with the article, with the major
difference being that it moves.

 Apart from the traveling actuality genre, actuality is one film genre that remains strongly related to still photography.
</item 10>

<item 11>
Riot on Sunset Strip
Riot on Sunset Strip is a 1967 counterculture-era exploitation movie, released by American International Pictures.

 It was filmed and released within four months of the late-1966 Sunset Strip curfew riots.
</item 11>

<item 12>
Paul Schrader
Paul Joseph Schrader (born July 22, 1946) is an American screenwriter, film director, and film critic.

 Schrader wrote or co-wrote screenplays for four Martin Scorsese films: "Taxi Driver" (1976), "Raging Bull" (1980), "The Last Temptation of Christ" (1988), and
"Bringing Out the Dead" (1999).

 Schrader has also directed 18 feature films, including his directing debut crime drama, "Blue Collar" (co-written with his brother, Leonard Schrader), the
crime drama "Hardcore" (a loosely autobiographical film also written by Schrader), his 1982 remake of the horror classic "Cat People", the crime drama "American
Gigolo" (1980), the biographical drama "" (1985), the cult film "Light Sleeper" (1992), the drama "Affliction" (1997), the biographical film "Auto Focus"
(2002), and the erotic dramatic thriller "The Canyons" (2013).
</item 12>

<item 13>
All Ages: The Boston Hardcore Film
All Ages: The Boston Hardcore Film, a Gallery East Production in association with Stone Films/NYC, is a documentary directed by Drew Stone, which had its world
premier at the Independent Film Festival of Boston on April 27, 2012.

 The film features interviews, archival footage and the music of Boston’s early hardcore bands including Deep Wound, DYS, Gang Green, Impact Unit, Jerry's Kids,
Negative FX, SS Decontrol, The Freeze and The F.U.'s.

 Also featured in the film are interviews with renowned author Michael Patrick MacDonald ("Easter Rising", "All Souls"), Actress Christine Elise McCarthy,
Advertising Executive Jonathan Anastas, Thrasher Magazine Editor Jake Phelps, "American Hardcore" Director Paul Rachman, and Newbury Comics owner Michael
Dreese.

 "All Ages" has been released on DVD with numerous extras and director's commentary.
</item 13>

<item 14>
The Celluloid Closet
The Celluloid Closet is a 1995 American documentary film directed and written by Rob Epstein and Jeffrey Friedman.

 The film is based on Vito Russo's book of the same name first published in 1981 and on lecture and film clip presentations he gave in 1972–1982.

 Russo had researched the history of how motion pictures, especially Hollywood films, had portrayed gay, lesbian, bisexual and transgender characters.
</item 14>

<item 15>
Film genre
A film genre is a motion picture category based on similarities in either the narrative elements or the emotional response to the film (namely, serious, comic,
etc.).

 Most theories of film genre are borrowed from literary genre criticism.

 The basic genres include fiction and documentary, from which subgenres have emerged, such as docufiction and docudrama.

 Other subgenres include the courtroom and trial-focused drama known as the legal drama.

 Types of fiction which may seem unrelated can also be combined to form hybrid subgenres, such as the melding of horror and comedy in the "Evil Dead" films.

 Other popular combinations are the romantic comedy and the action comedy film.
</item 15>

<item 16>
American Pie Presents: Band Camp
American Pie Presents: Band Camp (also known as American Pie: Band Camp) is a 2005 direct-to-DVD sex comedy film.

 It is the first installment in the "American Pie Presents" series and the fourth installment in the "American Pie" franchise.

 It was directed by Steve Rash and written by Brad Riddell.

 The film centers on Matt Stifler, younger brother of Steve Stifler.

 In this film, Matt is sent to the infamous band camp, where he is compelled to change his ways.
</item 16>

<item 17>
Combat Zone Wrestling
Combat Zone Wrestling (CZW) is an American independent wrestling promotion.

 In 1999, John Zandig and five of his students, Ric Blade, T.C.K, Lobo, Nick Gage, and Justice Pain (along with trainer Jon Dahmer) began to run professional
wrestling shows in New Jersey and Delaware, showcasing a brand of hardcore wrestling dubbed as "ultraviolence".

 Ladders, tables, steel folding chairs, thumbtacks, barbed wire, weed whackers, light tubes, panes of glass, and fire are all common elements of "ultraviolent
wrestling" in CZW.

 The company filled a niche for hardcore wrestling fans that had been left open by the folding of Extreme Championship Wrestling (ECW).

 CZW established themselves as the leading American hardcore wrestling promotion at the ECW Arena with their "Cage of Death 3" show in 2001, the year ECW
folded.
</item 17>

<item 18>
This Is the Life (2008 film)
This is the Life is a 2008 documentary film directed by Ava DuVernay, which chronicles the alternative hip hop movement that flourished in 1990s Los Angeles and
its legendary center, the Good Life Cafe.
</item 18>

<item 19>
Punk's Not Dead (2007 film)
Punk's Not Dead is a 2007 documentary film directed by Susan Dynner, an American hardcore punk fan.

 The film claims to infiltrate American clubs, malls, recording studios, etc. where it sets out to claim hardcore punk and pop punk music is "thriving" from an
American perspective.

 Its content features performances largely from 1980s hardcore bands and MTV skate punk and pop punk/rock acts.

 It also includes various interviews and behind-the-scenes footage with the bands, labels and fans.
</item 19>

<item 20>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 20>
=== END ITEM id=26ec4de5eb173b35 ===

=== ITEM id=49ab0a9ffaf9d22b ===
Gold sentences and facts:
Sentence 0: Mediastan is a 2013 documentary film about the 2010 United States diplomatic cables leak, directed by Johannes Wahlström and produced by Julian Assange, Rebecca O'Brien and Lauren Dark.
  Fact 0.0: Mediastan is a documentary film.
  Fact 0.1: Mediastan was released in 2013.
  Fact 0.2: Mediastan is about the 2010 United States diplomatic cables leak.
  Fact 0.3: Mediastan was directed by Johannes Wahlström.
  Fact 0.4: Mediastan was produced by Julian Assange.
  Fact 0.5: Mediastan was produced by Rebecca O'Brien.
  Fact 0.6: Mediastan was produced by Lauren Dark.
Sentence 1: Julian Paul Assange ( ; born Julian Paul Hawkins, 3 July 1971) is an Australian computer programmer and the founder of WikiLeaks, an organisation which he founded in 2006.
  Fact 1.0: Julian Paul Assange was born Julian Paul Hawkins.
  Fact 1.1: Julian Paul Assange was born on 3 July 1971.
  Fact 1.2: Julian Paul Assange is Australian.
  Fact 1.3: Julian Paul Assange is a computer programmer.
  Fact 1.4: Julian Paul Assange is the founder of WikiLeaks.
  Fact 1.5: WikiLeaks is an organisation.
  Fact 1.6: Julian Paul Assange founded WikiLeaks in 2006.

Retrieved items:
<item 1>
Admir Čavalić
Admir Čavalić is the Director of Association "Multi", a non-profit organization dedicated to promoting libertarian ideals in Bosnia and Herzegovina.

 "Multi" is the first non-profit organization registered in Bosnia and Herzegovina that advocates libertarian ideas.

 Čavalić is the director of OPEN Fest, biggest libertarian festival in Europe.

 Čavalić also works at Faculty of Economics University of Tuzla, as an assistant teacher.

 Čavalić with Dženan Smajić wrote "Islam and Free Market" in 2014.

 The book, that was published in Bosnian, provides arguments for Islam's connection with the ideas of economic liberalism.

 Čavalić made first bosnian documentary about economics, titled "Economy".
</item 1>

<item 2>
Profiles span journalists, artists, politicians, scholars and public figures: Nikola Mladenov founded Macedonia’s respected Fokus and inspired an
investigative-journalism award; Johannes Grenzfurthner leads art group monochrom; François Genoud financed Nazi networks and Middle Eastern militants; Edmund de
Unger collected Islamic art; Adel Ferdosipour hosts Iran’s Navad; Hans Aschenborn painted African wildlife; Katarina Ivanovska models and acts. Nicolae
Titulescu
</item 2>

<item 3>
Podsafe Music Network
Podsafe Music Network (PMN) was the primary archive of podsafe music (music available for use in podcasting without significant licensing difficulties) on the
internet.

 It was established by Mevio, a podcast production company founded by Adam Curry and Ron Bloom, in the summer of 2005.

 The network's website provides tools for musicians and for podcasters, and also makes streamed music available to the casual listener.
</item 3>

<item 4>
Matthew O'Neill (filmmaker)
Matthew O'Neill is a documentary filmmaker best known for his work on the HBO film "Baghdad ER", for which he and co-creator Jon Alpert won three Emmy Awards.
</item 4>

<item 5>
Profiles span companies, organizations, people, and technologies: Pharma Medica conducts pharmaceutical trials in Ontario and Missouri; Genpact is a global
BPM/IT firm, formerly led by Pramod Bhasin; Summit BHC operates U.S. addiction-treatment centers. Triple Canopy merged with Academi in 2014 to form Constellis.
Other subjects include geothermal binary-cycle power, FuelCell Energy, packaging maker Krones, Polish firms, media and investment groups, retailers,
</item 5>

<item 6>
Low Transit Industries
Low Transit Industries was an independent record label founded in Melbourne, Australia in 1999 by Darren Smallman (BATTLE WORLDWIDE) and Simon Baird.

 The label toured and released bands across the world until 2010 when the partners closed operations due to Darren Smallman moving to the UK where he now runs
BATTLE WORLDWIDE which is a record label, book publisher, music publisher and PR services company.
</item 6>

<item 7>
Shamal Sabri
Shamal Sabri (Kurdish: شه‌مال سه‌بری), (born 9 November 1985), is an independent Kurdish award-winning film producer and Duhok International Film Festival
Artistic Director, graduated from Duhok University with BA in English Literature.

.

 He was born in the city of Duhok (Kurdish: دهوك) in Iraqi Kurdistan.

 Apart from being one of the co-founders of Duhok IFF in 2009, he has worked in many other fields of video productions, produced many commercials and music
videos in NV Production and Vin TV.

 Throughout his film carrier, he has contributed in many award-winning films as an assistant director, production manager, assistant producer and line producer.

 His latest contributions were in many films such as "Before Snowfall" by Hisham Zaman, "The Swallow" by Mano Khalil, "Memories on Stone" by Shawkat Amin Korki
and Michael by Kurdo Duski.
</item 7>

<item 8>
Midland F1 Racing
Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.

 It competed in the 2006 Formula One season with drivers Christijan Albers and Tiago Monteiro.

 The team was created by the renaming of Jordan Grand Prix after its purchase by Canadian businessman, and owner of the Midland Group, Alex Shnaider.

 The team was registered as the first Russian Formula One team, reflecting Shnaider's roots, although it continued to be based in the United Kingdom, at
Jordan's Silverstone factory.

 Towards the end of the 2006 season, the team was sold to Spyker Cars N.V.; the team raced in its last three Grands Prix under the official name "Spyker MF1
Racing".

 In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
</item 8>

<item 9>
Milan (2004 film)
Milan is a 2004 romantic drama film released under Star Cinema, ABS-CBN Film Productions, Inc. in the Philippines.

 It stars Claudine Barretto and Piolo Pascual.

 It is a love story written by Raymond Lee, and under Olivia Lamasan's direction.

 The movie made more than P100 million in the box office.
</item 9>

<item 10>
Mediastan
Mediastan is a 2013 documentary film about the 2010 United States diplomatic cables leak, directed by Johannes Wahlström and produced by Julian Assange, Rebecca
O'Brien and Lauren Dark.
</item 10>

<item 11>
Micom Film and TV Productions
It was a family based company with long tradition in show and entertainment business.

 Micom produced around 30.000 minutes of program for National TV Slovenia and other media.

 In 2002 company stopped producing because of the tragedy in the family.

 Both sons went separate way and build their own Film and TV production house.
</item 11>

<item 12>
Blinding Edge Pictures
Blinding Edge Pictures is an American film production company, founded in 2000 by M. Night Shyamalan, which is known for producing films written and directed by
Shyamalan like "Unbreakable" (2000), "Signs" (2002), "The Village" (2004), "The Happening" (2008), "After Earth" (2013), "The Visit" (2015) and "Split" (2017).

 In 2015, the company released its first television series "Wayward Pines".
</item 12>

<item 13>
Music West Records
Music West Records was an independent record company founded by Allan Kaplan on December 1985 in San Rafael, California.

 The company was initially formed to promote Ray Lynch.

 During its run, artists released under the record company included Jim Chappell, Kenneth Nash, Chris Spheeris, and Øystein Sevåg.

 According to Gary Chappell, the manufacturer for Music West, the artists originated independently, claiming that the company's idea "has a statement that comes
directly from the
</item 13>

<item 14>
Shamal Sabri
He has proven himself over and over as an important player in Kurdistan's developing film industry and eventually earned the position of Artistic Director of
Duhok IFF in 2016.

 Shamal is the head of submission committee for films representing Iraq in the Asia Pacific Screen Awards.
</item 14>

<item 15>
Pharma Medica
Pharma Medica Research Inc. is an American research and development company that works with pharmaceutical companies and performs clinical trials in the
pharmaceutical and biotechnology industry.

 The company is based in Toronto, Canada with headquarters in Mississauga, Ontario.

 Pharma Medica has locations in Scarborough, Ontario and St. Charles, Missouri.
</item 15>

<item 16>
The text surveys diverse religious, political, civic, and governmental groups. The Atman Foundation, a Brahma Kumaris offshoot, faced a false collective-suicide
scare in Tenerife. Montenegro’s 2006 “Eagle’s Flight” operation arrested 17 alleged militants. Greece’s anarchist Conspiracy of Fire Cells carried out bombings;
the Indian National Council supported independence efforts. Other entries cover Sahara-Sahel environmental work, a declining Indian Trotskyist group,
Arab-American civil rights, diplomacy,
</item 16>

<item 17>
Sahara and Sahel Observatory
The Sahara and Sahel Observatory (French: "Observatoire du Sahara et du Sahel" , OSS) is an African intergovernmental organisation established in 1992 and based
in Tunis, Tunisia.

 Its aim is to protect the environment in Sahara and Sahel, supervise the usage of natural resources in the region, and lobby for environmental accords,
especially those pertaining desertification and climate change.

 The membership of the organisation comprises 22 African countries, five countries outside Africa (Canada, France, Germany, Italy, Switzerland), ten
international organisations (including five sub-regional representatives from West, East and North Africa) and one non-governmental organisation.

 The organisation raised €17 million between 2006 and 2011.

 In April 2016, the Kingdom of Morocco was elected to a four-year term presiding the organisation.
</item 17>

<item 18>
Scott Free Productions
Scott Free Productions is a British film and television production company founded by filmmakers and brothers Ridley Scott and Tony Scott.

 They formed the feature film development company Percy Main Productions in 1980, naming the company after the English village Percy Main, where their father
grew up.

 The company was renamed to Scott Free Productions in 1995.

 Scott Free has produced films ranging from the 2000 Hollywood blockbuster "Gladiator" (2000) to "smaller pictures" like "Cracks" (2009).

 Between productions of "White Squall" (1996) and "G.I. Jane" (1997), Ridley Scott reorganized the company.
</item 18>

<item 19>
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
</item 19>

<item 20>
Maya Deren Award
The American Film Institute Award for Independent Film and Video Artists, subtitled and generally known as the Maya Deren Award, was an award presented to
filmmakers and video artists by the American Film Institute to honor independent filmmaking.

 Named for the avant-garde experimental film artist Maya Deren, it was given from 1986 through 1996.
</item 20>
=== END ITEM id=49ab0a9ffaf9d22b ===

=== ITEM id=36dfe33d7b2dbd92 ===
Gold sentences and facts:
Sentence 0: Angular cheilitis can be caused by infection , irritation , or allergies . Infections include by fungi such as Candida albicans and bacteria such as Staph . aureus . Irritants include poorly fitting dentures , licking the lips or drooling , mouth breathing resulting in a dry mouth , sun exposure , overclosure of the mouth , smoking , and minor trauma . Allergies may include substances like toothpaste , makeup , and food . Often a number of factors are involved . Other factors may include poor nutrition or poor immune function . Diagnosis may be helped by testing for infections and patch testing for allergies .
  Fact 0.0: Angular cheilitis can be caused by infection.
  Fact 0.1: Angular cheilitis can be caused by irritation.
  Fact 0.2: Angular cheilitis can be caused by allergies.
  Fact 0.3: Infections that cause angular cheilitis include infection by fungi such as Candida albicans.
  Fact 0.4: Infections that cause angular cheilitis include infection by bacteria such as Staph. aureus.
  Fact 0.5: Irritants that cause angular cheilitis include poorly fitting dentures.
  Fact 0.6: Irritants that cause angular cheilitis include licking the lips or drooling.
  Fact 0.7: Irritants that cause angular cheilitis include mouth breathing resulting in a dry mouth.
  Fact 0.8: Irritants that cause angular cheilitis include sun exposure.
  Fact 0.9: Irritants that cause angular cheilitis include overclosure of the mouth.
  Fact 0.10: Irritants that cause angular cheilitis include smoking.
  Fact 0.11: Irritants that cause angular cheilitis include minor trauma.
  Fact 0.12: Allergies that cause angular cheilitis may include substances like toothpaste.
  Fact 0.13: Allergies that cause angular cheilitis may include substances like makeup.
  Fact 0.14: Allergies that cause angular cheilitis may include substances like food.
  Fact 0.15: Often a number of factors are involved in angular cheilitis.
  Fact 0.16: Other factors may include poor nutrition.
  Fact 0.17: Other factors may include poor immune function.
  Fact 0.18: Diagnosis of angular cheilitis may be helped by testing for infections.
  Fact 0.19: Diagnosis of angular cheilitis may be helped by patch testing for allergies.

Retrieved items:
<item 1>
Angular cheilitis
This involves having dentures properly fitted and disinfected . Commercial preparations are marketed for this purpose , although dentures may be left in dilute
( 1 : 10 concentration ) household bleach overnight , but only if they are entirely plastic and do not contain any metal parts , and with rinsing under clean
water before use . Improved denture hygiene is often required thereafter , including not wearing the denture during sleep and cleaning it daily . For more
information , see Denture - related stomatitis . Secondly , there may be a need to increase the vertical dimension of the lower face to prevent overclosure of
the mouth and formation of deep skin folds . This may require the construction of a new denture with an adjusted bite . Rarely , in cases resistant to normal
treatments , surgical procedures such as collagen injections ( or other facial fillers such as autologous fat or crosslinked hyaluronic acid ) are used in an
attempt to restore the normal facial contour . Other measures which seek to reverse the local factors that may be contributing to the condition include
improving oral hygiene , stopping smoking or other tobacco habits and use of a barrier cream ( e.g. zinc oxide paste ) at night .
</item 1>

<item 2>
Angular cheilitis
Examples include cocaine , methamphetamines , heroin , and hallucinogens . Allergic contact dermatitis ( edit ) See also : Allergic contact cheilitis , Allergic
contact dermatitis , and Allergic contact stomatitis Patch test Allergic reactions may account for about 25 -- 34 % of cases of generalized cheilitis ( i.e. ,
inflammation not confined to the angles of the mouth ) . It is unknown how frequently allergic reactions are responsible for cases of angular cheilitis , but
any substance capable of causing generalized allergic cheilitis may present involving the corners of the mouth alone . Examples of potential allergens include
substances that may be present in some types of lipstick , toothpaste , acne products , cosmetics , chewing gum , mouthwash , foods , dental appliances , and
materials from dentures or mercury containing amalgam fillings . It is usually impossible to tell the difference between irritant contact dermatitis and
allergic contact dermatitis without a patch test . Diagnosis ( edit ) Photographic Comparison of : 1 ) a Canker Sore - inside the mouth , 2 ) Herpes , 3 )
Angular Cheilitis and 4 ) Chapped Lips .
</item 2>

<item 3>
Angular cheilitis
; Jeffrey T.S. Hsu , M.D. ; Kenneth A. Arndt ( eds . ) . Primary Care Dermatology . Lippincott Williams & Wilkins , 2010 . p. 265 . ISBN 978 - 0 - 7817 - 9378 -
0 . Archived from the original on 2017 - 09 - 10 . ^ Jump up to : Neville BW , Damm DD , Allen CA , Bouquot JE ( 2002 ) . Oral & maxillofacial pathology ( 2nd
ed . ) . Philadelphia : W.B. Saunders . pp. 100 , 192 , 196 , 266 . ISBN 0721690033 . Jump up ^ Kerawala C ; Newlands C , eds. ( 2010 ) . Oral and maxillofacial
surgery . Oxford : Oxford University Press . p. 446 . ISBN 9780199204830 . ^ Jump up to : Greenberg MS , Glick M ( 2003 ) .
</item 3>

<item 4>
Angular cheilitis
Nutritional deficiencies may be a more common cause of AC in Third World countries . Chronic iron deficiency may also cause koilonychia ( spoon shaped deformity
of the fingernails ) and glossitis ( inflammation of the tongue ) . It is not completely understood how iron deficiency causes AC , but it is known that it
causes a degree of immunocompromise ( decreased efficiency of the immune system ) which may in turn allow an opportunistic infection of candida . Vitamin B2
deficiency ( ariboflavinosis ) may also cause AC , and other conditions such as redness of mucous membranes , magenta colored glossitis ( pink inflammation of
the tongue ) . Vitamin B5 deficiency may also cause AC , along with glossitis , and skin changes similar to seborrhoeic dermatitis around the eyes , nose and
mouth . Vitamin B12 deficiency is sometimes responsible for AC , and commonly occurs together with folate deficiency ( a lack of folic acid ) , which also
causes glossitis and megaloblastic anemia .
</item 4>

<item 5>
Angular cheilitis
A cold sore at the corner of the mouth behaves similarly to elsewhere on the lips , and follows a pattern of vesicle ( blister ) formation followed by rupture
leaving a crusted sore which resolves in about 7 -- 10 days , and recurs in the same spot periodically , especially during periods of stress . Rather than
utilizing antifungal creams , angular herpes simplex is treated in the same way as a cold sore , with topical antiviral drugs such as aciclovir . Irritation
contact dermatitis ( edit ) A famous sketch by Leonardo da Vinci in preparation to depict the face of Judas Iscariot in The Last supper . The subject shows
overclosure of the jaws and loss of facial support around the mouth . Pronounced skin folds extending from the corner of the mouth . Main article : Irritant
contact dermatitis 22 % of cases of angular cheilitis are due to irritants . Saliva contains digestive enzymes , which may have a degree of digestive action on
tissues if they are left in contact . The corner of the mouth is normally exposed to saliva more than any other part of the lips .
</item 5>

<item 6>
Angular cheilitis
Candida can be detected in 93 % of angular cheilitis lesions . This organism is found in the mouths of about 40 % of healthy individuals , and it is considered
by some to be normal commensal component of the oral microbiota . However , Candida shows dimorphism , namely a yeast form which is thought to be relatively
harmless and a pathogenic hyphal form which is associated with invasion of host tissues . Potassium hydroxide preparation is recommended by some to help
distinguish between the harmless and the pathogenic forms , and thereby highlight which cases of angular cheilitis are truly caused by Candida . The mouth may
act as a reservoir of Candida that reinfects the sores at the corners of the mouth and prevents the sores from healing . A lesion caused by recurrence of a
latent herpes simplex infection can occur in the corner of the mouth . This is herpes labialis ( a cold sore ) , and is sometimes termed `` angular herpes
simplex '' .
</item 6>

<item 7>
Angular cheilitis
In chronic angular cheilitis , there may be suppuration ( pus formation ) , exfoliation ( scaling ) and formation of granulation tissue . Sometimes contributing
factors can be readily seen , such as loss of lower face height from poorly made or worn dentures , which results in mandibular overclosure ( `` collapse of
jaws '' ) . If there is a nutritional deficiency underlying the condition , various other signs and symptoms such as glossitis ( swollen tongue ) may be present
. In people with angular cheilitis who wear dentures , often there may be erythematous mucosa underneath the denture ( normally the upper denture ) , an
appearance consistent with denture - related stomatitis . Typically the lesions give symptoms of soreness , pain , pruritus ( itching ) or burning or a raw
feeling . Causes ( edit ) Angular cheilitis is thought to be multifactorial disorder of infectious origin , with many local and systemic predisposing factors .
The sores in angular cheilitis are often infected with fungi ( yeasts ) , bacteria , or a combination thereof ; this may represent a secondary , opportunistic
infection by these pathogens .
</item 7>

<item 8>
Angular cheilitis
Infections include by fungi such as Candida albicans and bacteria such as Staph . aureus . Irritants include poorly fitting dentures , licking the lips or
drooling , mouth breathing resulting in a dry mouth , sun exposure , overclosure of the mouth , smoking , and minor trauma . Allergies may include substances
like toothpaste , makeup , and food . Often a number of factors are involved . Other factors may include poor nutrition or poor immune function . Diagnosis may
be helped by testing for infections and patch testing for allergies . Treatment for angular cheilitis is typically based on the underlying causes along with the
use of a barrier cream . Frequently an antifungal and antibacterial cream is also tried . Angular cheilitis is a fairly common problem , with estimates that it
affects 0.7 % of the population . It occurs most often in the 30s to 60s , although is also relatively common in children . In the developing world , iron and
vitamin deficiencies are a common cause .
</item 8>

<item 9>
Angular cheilitis
The term `` cheilocandidiasis '' describes exfoliative ( flaking ) lesions of the lips and the skin around the lips , and is caused by a superficial candidal
infection due to chronic lip licking . Less severe cases occur during cold , dry weather , and is a form of chapped lips . Individuals may lick their lips in an
attempt to provide a temporary moment of relief , only serving to worsen the condition . The sunscreen in some types of lip balm degrades over time into an
irritant . Using expired lipbalm can initiate mild angular cheilitis , and when the person applies more lipbalm to alleviate the cracking , it only aggravates
it . Because of the delayed onset of contact dermatitis and the recovery period lasting days to weeks , people typically do not make the connection between the
causative agent and the symptoms . Nutritional deficiencies ( edit ) Several different nutritional deficiency states of vitamins or minerals have been linked to
AC . It is thought that in about 25 % of people with AC , iron deficiency or deficiency of B vitamins are involved . Nutritional deficiencies may be a more
common cause of AC in Third World countries .
</item 9>

<item 10>
Angular cheilitis
Inflammatory bowel diseases ( such as Crohn 's disease or ulcerative colitis ) can be associated with angular cheilitis . In Crohn 's , it is likely the result
of malabsorption and immunosuppressive therapy which gives rise to the sores at the corner of the mouth . Glucagonomas are rare pancreatic endocrine tumors
which secrete glucagon , and cause a syndrome of dermatitis , glucose intolerance , weight loss and anemia . AC is a common feature of glucagonoma syndrome .
Infrequently , angular cheilitis may be one of the manifestations of chronic mucocutaneous candidiasis , and sometimes cases of oropharyngeal or esophageal
candidiasis may accompany angular cheilitis . Angular cheilitis may be present in human immunodeficiency virus infection , neutropenia , or diabetes . Angular
cheilitis is more common in people with eczema because their skin is more sensitive to irritants .
</item 10>

<item 11>
Angular cheilitis
The corner of the mouth is normally exposed to saliva more than any other part of the lips . Reduced lower facial height ( vertical dimension or facial support
) is usually caused by edentulism ( tooth loss ) , or wearing worn down , old dentures or ones which are not designed optimally . This results in overclosure of
the mandible ( collapse of the jaws ) , which extenuates the angular skin folds at the corners of the mouth , in effect creating an intertriginous skin crease .
The tendency of saliva to pool in these areas is increased , constantly wetting the area , which may cause tissue maceration and favors the development of a
yeast infection . As such , angular cheilitis is more commonly seen in edentulous people ( people without any teeth ) . It is by contrast uncommon in persons
who retain their natural teeth . Angular cheilitis is also commonly seen in denture wearers . Angular cheilitis is present in about 30 % of people with denture
- related stomatitis .
</item 11>

<item 12>
Angular cheilitis
cell Focal epithelial hyperplasia Fordyce spots Hairy leukoplakia Hand , foot and mouth disease Hereditary benign intraepithelial dyskeratosis Herpangina Herpes
zoster Intraoral dental sinus Leukoedema Leukoplakia Lichen planus Linea alba Lupus erythematosus Melanocytic nevus Melanocytic oral lesion Molluscum
contagiosum Morsicatio buccarum Oral cancer Benign : Squamous cell papilloma Keratoacanthoma Malignant : Adenosquamous carcinoma Basaloid squamous carcinoma
Mucosal melanoma Spindle cell carcinoma Squamous cell carcinoma Verrucous carcinoma Oral florid papillomatosis Oral melanosis Smoker 's melanosis Pemphigoid
Benign mucous membrane Pemphigus Plasmoacanthoma Stomatitis Aphthous Denture - related Herpetic Smokeless tobacco keratosis Submucous fibrosis Ulceration Riga
-- Fede disease Verruca vulgaris Verruciform xanthoma White sponge nevus Teeth ( pulp , dentin ,
</item 12>

<item 13>
Angular cheilitis
Such examples include people with anorexia nervosa . Other disorders may cause lip enlargement ( e.g. orofacial granulomatosis ) , which alters the local
anatomy and extenuates the skin folds at the corners of the mouth . More still may be involved because they affect the immune system , allowing normally
harmless organisms like Candida to become pathogenic and cause an infection . Xerostomia ( dry mouth ) is thought to account for about 5 % of cases of AC .
Xerostomia itself has many possible causes , but commonly the cause may be side effects of medications , or conditions such as Sjögren 's syndrome . Conversely
, conditions which cause drooling or sialorrhoea ( excessive salivation ) can cause angular cheilitis by creating a constant wet environment in the corners of
the mouth . About 25 % of people with Down syndrome appear to have AC . This is due to relative macroglossia , an apparently large tongue in a small mouth ,
which may constantly stick out of the mouth causing maceration of the corners of the mouth with saliva .
</item 13>

<item 14>
Angular cheilitis
Atlas of Diseases of the Oral Mucosa . Saunders . ISBN 9780721672649 . Archived from the original on 10 September 2017 . Retrieved 17 September 2014 . Angular
cheilosis : The lateral lip fissures , well known among denture wearers , have been called by a variety of names , such as `` rhagades '' , `` perleche '' , ``
angular cheilitis '' , and `` angular cheilosis '' . ^ Jump up to : Park , KK ; Brodell , RT ; Helms , SE ( June 2011 ) . `` Angular cheilitis , part 1 : local
etiologies '' . Cutis. 87 ( 6 ) : 289 -- 95 . PMID 21838086 . ^ Jump up to : Lyons , Faye ( 2014 ) . Dermatology for the Advanced Practice Nurse . Springer
Publishing Company . p. 95 . ISBN 9780826136442 . Archived from the original on 2016 - 08 - 16 .
</item 14>

<item 15>
Angular cheilitis
papillary hyperplasia Stomatitis nicotina Torus palatinus Oral mucosa -- Lining of mouth Amalgam tattoo Angina bullosa haemorrhagica Behçet 's disease Bohn 's
nodules Burning mouth syndrome Candidiasis Condyloma acuminatum Darier 's disease Epulis fissuratum Erythema multiforme Erythroplakia Fibroma Giant - cell Focal
epithelial hyperplasia Fordyce spots Hairy leukoplakia Hand ,
</item 15>

<item 16>
Angular cheilitis
In the developing world , iron and vitamin deficiencies are a common cause . Contents ( hide ) 1 Signs and symptoms 2 Causes 2.1 Infection 2.2 Irritation
contact dermatitis 2.3 Nutritional deficiencies 2.4 Systemic disorders 2.5 Drugs 2.6 Allergic contact dermatitis 3 Diagnosis 3.1 Classification 4 Management 5
Prognosis 6 Epidemiology 7 References 8 External links Signs and symptoms ( edit ) Angular cheilitis -- a fissure running in the corner of the mouth with
reddened , irritated facial skin adjacent . A fairly mild case of angular cheilitis extending onto the facial skin in a young person ( affected area is within
the black oval ) . Angular cheilitis is a fairly non specific term which describes the presence of an inflammatory lesion in a particular anatomic site ( i.e.
the corner of the mouth ) . As there are different possible causes and contributing factors from one person to the next , the appearance of the lesion is
somewhat variable . The lesions are more commonly symmetrically present on both sides of the mouth , but sometimes only one side may be affected .
</item 16>

<item 17>
Angular cheilitis
In some cases , the lesion may be confined to the mucosa of the lips , and in other cases the lesion may extend past the vermilion border ( the edge where the
lining on the lips becomes the skin on the face ) onto the facial skin . Initially , the corners of the mouth develop a gray - white thickening and adjacent
erythema ( redness ) . Later , the usual appearance is a roughly triangular area of erythema , edema ( swelling ) and breakdown of skin at either corner of the
mouth . The mucosa of the lip may become fissured ( cracked ) , crusted , ulcerated or atrophied . There is not usually any bleeding . Where the skin is
involved , there may be radiating rhagades ( linear fissures ) from the corner of the mouth . Infrequently , the dermatitis ( which may resemble eczema ) can
extend from the corner of the mouth to the skin of the cheek or chin . If Staphylococcus aureus is involved , the lesion may show golden yellow crusts .
</item 17>

<item 18>
Angular cheilitis
It is thought that reduced vertical dimension of the lower face may be a contributing factor in up to 11 % of elderly persons with angular cheilitis and in up
to 18 % of denture wearers who have angular cheilitis . Reduced vertical dimension can also be caused by tooth migration , wearing orthodontic appliances , and
elastic tissue damage caused by ultraviolet light exposure and smoking . Habits or conditions that keep the corners of the mouth moist might include chronic lip
licking , thumb sucking ( or sucking on other objects such as pens , pipes , lollipops ) , dental cleaning ( e.g. flossing ) , chewing gum , hypersalivation ,
drooling and mouth breathing . Some consider habitual lip licking or picking to be a form of nervous tic , and do not consider this to be true angular cheilitis
, instead calling it perlèche ( derived from the French word pourlècher meaning `` to lick one 's lips '' ) , or `` factitious cheilitis '' is applied to this
habit .
</item 18>

<item 19>
Angular cheilitis
Angular cheilitis - wikipedia Angular cheilitis Jump to : navigation , search Angular cheilitis Synonyms Rhagades , perlèche , cheilosis , angular cheilosis ,
commissural cheilitis , angular stomatitis Bilateral angular cheilitis in an elderly individual with false teeth , iron deficiency anemia and dry mouth
Pronunciation / kaɪˈlaɪtɪs / Specialty Dermatology Symptoms Redness , skin breakdown and crusting at the corner of the mouth Usual onset Children , 30s to 60s
Duration Days to years Causes Infection , irritation , allergies Treatment Based on cause , barrier cream Frequency 0.7 % of the population Angular cheilitis (
AC ) , is inflammation of one or both corners of the mouth . Often the corners are red with skin breakdown and crusting . It can also be itchy or painful . The
condition can last for days to years . Angular cheilitis is a type of cheilitis ( inflammation of the lips ) . Angular cheilitis can be caused by infection ,
irritation , or allergies . Infections include by fungi such as Candida albicans and bacteria such as Staph .
</item 19>

<item 20>
Angular cheilitis
External links ( edit ) Classification V T D ICD - 10 : K13. 0 ICD - 9 - CM : 528.5 , 686.8 MeSH : D002613 Wikimedia Commons has media related to Angular
cheilitis . Oral and maxillofacial pathology ( K00 -- K06 , K11 -- K14 , 520 -- 525 , 527 -- 529 ) Lips Cheilitis Actinic Angular Plasma cell Cleft lip
Congenital lip pit Eclabium Herpes labialis Macrocheilia Microcheilia Nasolabial cyst Sun poisoning Trumpeter 's wart Tongue Ankyloglossia Black hairy tongue
Caviar tongue Crenated tongue Cunnilingus tongue Fissured tongue Foliate papillitis Glossitis Geographic tongue Median rhomboid glossitis Transient lingual
papillitis Glossoptosis Hypoglossia Lingual thyroid Macroglossia Microglossia Rhabdomyoma Palate Bednar 's aphthae Cleft palate High - arched palate Palatal
cysts of the newborn Inflammatory papillary hyperplasia Stomatitis nicotina Torus palatinus Oral mucosa
</item 20>
=== END ITEM id=36dfe33d7b2dbd92 ===

=== ITEM id=54a2cb9e4eaff713 ===
Gold sentences and facts:
Sentence 0: No . Title Original air date `` The Dark Dream Begins '' `` Kuroki Yume no Hajimari '' ( 黒き 夢 の はじまり ) August 28 , 2016 Elizabeth Liones goes to the Boar Hat , where all her friends are still asleep following the festival . After Elizabeth is greeted by Hawk outside , Meliodas introduces her to a meat pie made with vegetables that looks like Hawk , but it turns out to be unfit for human consumption . Meliodas has the idea of using pork as the main ingredient , which causes Hawk to make haste out of the bar . Meliodas comes up with a contest for his friends , in which he will obey any order for a day from whoever catches Hawk first . However , Hawk manages to outsmart them due to his small size . Hawk returns to the Boar Hat and eats food scraps made by Ban , who is declared the winner as a result . At night , Meliodas takes Elizabeth back to the palace while also assuring that his purpose in life is to protect her . Meliodas then goes to the catacombs to see the Horn of Cernunnos . When the goddess vessel taunts him for his reputation as a demon , Meliodas destroys the Horn of Cernunnos in retaliation . `` Our Fighting Festival '' `` Futari no Ken'ka Matsuri '' ( 二 人 の 喧嘩 祭り ) September 4 , 2016 Ban walks up to a mountaintop to finally settle matters with Meliodas , but the former is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part of an audience . Merlin casts a gigantic cubic barrier around Meliodas and Ban in order for the spectators to safely watch the fight . Meanwhile , King and Hauser have their own fight to win the attention of Diane . Ban initiates a brutal attack on Meliodas that somehow weakens most of the spectators . The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break . They remain friends and head back down to the Boar Hat for a drink . `` In Pursuit of First Love '' `` Hatsukoi o Oikakete '' ( 初恋 を 追いかけ て ) September 11 , 2016 King still hesitates to confess his feelings for Diane . Meanwhile , Diane leaves the Boar Hat and heads to a construction site in town , recalling the devastating collateral damage she caused due to her immense size . The construction workers there apologize to her and thank her for saving the kingdom . When King comes to see Diane , the two decide to play a game of tag across town . Outside a church , a wedding ceremony is interrupted by a demon , in which Diane and King combine their skills in defeating the demon . King asks Diane if she regained her memories , and she answers him with a kiss on his cheek . The moment is ruined when a brick suddenly falls on his head , and he later wakes up next to her , having forgotten what they did during the day . `` The Shape of Love '' `` Ai no Katachi '' ( 愛 の かたち ) September 18 , 2016 Merlin agrees to be a waitress at the Boar Hat , but first she wants Meliodas and Gowther to follow Gilthunder to find out if he is being stalked by someone . Meanwhile , Gilthunder , Hauser and Griamore are each hit with falling debris in the streets , unaware of the situation . Gowther is distracted by a boy named Pelliot , who asks him to retrieve a fat cat off a roof . Since Gowther reminds Pelliot of his mother , who recently passed away , Gowther transforms into Pelliot 's mother for a moment and disappears when Pelliot 's father finds Pelliot . Meliodas finds Gilthunder , Hauser and Griamore at a restaurant , where he purposely spills coffee to expose Vivian , revealed as the stalker . Merlin punishes Vivian by planting a cursed ring on her finger , which will bring pain to her each time the curse is activated , and Merlin explains that the Ten Commandments are the highest class in the demon race . At the Boar Hat , Merlin quits her job as a waitress , while Hawk and Gowther fill in for the position , much to the guys ' dismay .
  Fact 0.0: The episode 'The Dark Dream Begins' (Japanese title 'Kuroki Yume no Hajimari', 黒き 夢 の はじまり) first aired on August 28, 2016.
  Fact 0.1: Elizabeth Liones goes to the Boar Hat, where all her friends are still asleep following the festival.
  Fact 0.2: After Elizabeth is greeted by Hawk outside, Meliodas introduces her to a meat pie made with vegetables that looks like Hawk.
  Fact 0.3: The meat pie made with vegetables turns out to be unfit for human consumption.
  Fact 0.4: Meliodas has the idea of using pork as the main ingredient.
  Fact 0.5: Using pork as the main ingredient causes Hawk to make haste out of the bar.
  Fact 0.6: Meliodas comes up with a contest for his friends.
  Fact 0.7: In the contest, Meliodas will obey any order for a day from whoever catches Hawk first.
  Fact 0.8: Hawk manages to outsmart the contestants due to his small size.
  Fact 0.9: Hawk returns to the Boar Hat and eats food scraps made by Ban.
  Fact 0.10: Ban is declared the winner as a result.
  Fact 0.11: At night, Meliodas takes Elizabeth back to the palace.
  Fact 0.12: Meliodas assures Elizabeth that his purpose in life is to protect her.
  Fact 0.13: Meliodas then goes to the catacombs to see the Horn of Cernunnos.
  Fact 0.14: When the goddess vessel taunts Meliodas for his reputation as a demon, Meliodas destroys the Horn of Cernunnos in retaliation.
  Fact 0.15: The episode 'Our Fighting Festival' (Japanese title 'Futari no Ken'ka Matsuri', 二 人 の 喧嘩 祭り) first aired on September 4, 2016.
  Fact 0.16: Ban walks up to a mountaintop to finally settle matters with Meliodas.
  Fact 0.17: Ban is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part of an audience.
  Fact 0.18: Merlin casts a gigantic cubic barrier around Meliodas and Ban so the spectators can safely watch the fight.
  Fact 0.19: King and Hauser have their own fight to win the attention of Diane, meanwhile.
  Fact 0.20: Ban initiates a brutal attack on Meliodas that somehow weakens most of the spectators.
  Fact 0.21: The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break.
  Fact 0.22: Meliodas and Ban remain friends and head back down to the Boar Hat for a drink.
  Fact 0.23: The episode 'In Pursuit of First Love' (Japanese title 'Hatsukoi o Oikakete', 初恋 を 追いかけ て) first aired on September 11, 2016.
  Fact 0.24: King still hesitates to confess his feelings for Diane.
  Fact 0.25: Diane leaves the Boar Hat and heads to a construction site in town.
  Fact 0.26: Diane recalls the devastating collateral damage she caused due to her immense size.
  Fact 0.27: The construction workers at the site apologize to Diane and thank her for saving the kingdom.
  Fact 0.28: When King comes to see Diane, the two decide to play a game of tag across town.
  Fact 0.29: Outside a church, a wedding ceremony is interrupted by a demon.
  Fact 0.30: Diane and King combine their skills in defeating the demon.
  Fact 0.31: King asks Diane if she regained her memories, and she answers him with a kiss on his cheek.
  Fact 0.32: The moment is ruined when a brick suddenly falls on King's head.
  Fact 0.33: King later wakes up next to Diane, having forgotten what they did during the day.
  Fact 0.34: The episode 'The Shape of Love' (Japanese title 'Ai no Katachi', 愛 の かたち) first aired on September 18, 2016.
  Fact 0.35: Merlin agrees to be a waitress at the Boar Hat.
  Fact 0.36: Before taking the waitress job, Merlin wants Meliodas and Gowther to follow Gilthunder to find out if he is being stalked by someone.
  Fact 0.37: Gilthunder, Hauser and Griamore are each hit with falling debris in the streets, unaware of the situation.
  Fact 0.38: Gowther is distracted by a boy named Pelliot, who asks him to retrieve a fat cat off a roof.
  Fact 0.39: Gowther reminds Pelliot of his mother, who recently passed away.
  Fact 0.40: Gowther transforms into Pelliot's mother for a moment.
  Fact 0.41: Gowther disappears when Pelliot's father finds Pelliot.
  Fact 0.42: Meliodas finds Gilthunder, Hauser and Griamore at a restaurant.
  Fact 0.43: Meliodas purposely spills coffee to expose Vivian.
  Fact 0.44: Vivian is revealed as the stalker.
  Fact 0.45: Merlin punishes Vivian by planting a cursed ring on her finger.
  Fact 0.46: The cursed ring will bring pain to Vivian each time the curse is activated.
  Fact 0.47: Merlin explains that the Ten Commandments are the highest class in the demon race.
  Fact 0.48: At the Boar Hat, Merlin quits her job as a waitress.
  Fact 0.49: Hawk and Gowther fill in for the waitress position.
  Fact 0.50: Hawk and Gowther filling in for the waitress position is much to the guys' dismay.

Retrieved items:
<item 1>
List of The Seven Deadly Sins episodes
Merlin punishes Vivian by planting a cursed ring on her finger , which will bring pain to her each time the curse is activated , and Merlin explains that the
Ten Commandments are the highest class in the demon race . At the Boar Hat , Merlin quits her job as a waitress , while Hawk and Gowther fill in for the
position , much to the guys ' dismay . The Seven Deadly Sins : Revival of the Commandments ( edit ) No . Title Original air date 0 `` The Seven Deadly Sins
Revival of The Commandments - Prologue - '' `` Nanatsu no Taizai Imashime no Fukkatsu - Joshō - '' ( 七 つの 大罪 戒め の 復活 - 序章 - ) January 6 , 2018 A recap of the
first season with additional scenes .
</item 1>

<item 2>
List of The Seven Deadly Sins episodes
The six of them regroup back at Dalmary Town , where Dana , revealed to still be alive , treats them to a meal as a courtesy . Meanwhile , King , the Grizzly 's
Sin of Sloth , is shown to be allied with Gilthunder . 7 `` A Touching Reunion '' `` Kandō no Saikai '' ( 感動 の 再会 ) November 16 , 2014 During a flashback , Ban
seeks for the Fountain of Youth deep inside the Fairy King 's Forest , but he is repeatedly thwarted by Elaine , Holy Maiden of the Fountain of Youth . However
, Elaine realizes that Ban is different from other humans . Ban wants the Fountain of Youth in hopes of gaining something good in his life . In the present ,
Meliodas , Elizabeth , Hawk , Diane and Ban make plans to go to the Capital of the Dead . Ban wanders off in a nearby village and encounters King , in which the
former does not recognize the latter at first . The two start fighting until the others find Ban , causing King to fly away in silence .
</item 2>

<item 3>
List of The Seven Deadly Sins episodes
Meanwhile , King and Hauser have their own fight to win the attention of Diane . Ban initiates a brutal attack on Meliodas that somehow weakens most of the
spectators . The fight ends in a stalemate after the two of them exchange rapid punches that cause the barrier to break . They remain friends and head back down
to the Boar Hat for a drink . `` In Pursuit of First Love '' `` Hatsukoi o Oikakete '' ( 初恋 を 追いかけ て ) September 11 , 2016 King still hesitates to confess his
feelings for Diane . Meanwhile , Diane leaves the Boar Hat and heads to a construction site in town , recalling the devastating collateral damage she caused due
to her immense size . The construction workers there apologize to her and thank her for saving the kingdom . When King comes to see Diane , the two decide to
play a game of tag across town . Outside a church , a wedding ceremony is interrupted by a demon , in which Diane and King combine their skills in defeating the
demon . King asks Diane if she regained her memories , and she answers him with a kiss on his cheek .
</item 3>

<item 4>
List of The Seven Deadly Sins episodes
Meanwhile , Ban escapes from his cell , but Jericho fails to subdue him . `` Even If You Should Die '' `` Tatoe Anata ga Shindemo '' ( たとえ あなた が 死ん でも )
November 2 , 2014 As Golgius attempts to take Meliodas 's sword , Meliodas awakens with no sign of being poisoned , proceeding to blast an aura that causes
Golgius to flee . Meliodas , Elizabeth and Hawk find Golgius , who stabs Dana through the back and then attacks the three using his power of invisibility . Once
Meliodas forces Golgius to retreat by horse , Meliodas later consoles Elizabeth after she blames herself for the death of Dana , whose daughter Sennett is
imprisoned inside Baste Dungeon . When Meliodas , Elizabeth and Hawk set off to Baste Dungeon , they encounter Diane , who suddenly attacks them after
succumbing to hypnosis by Ruin at the sound of his bell .
</item 4>

<item 5>
List of The Seven Deadly Sins episodes
`` The Sword of the Holy Knight '' `` Seikishi no Ken '' ( 聖 騎士 の 剣 ) October 12 , 2014 Holy Knight Gilthunder plants his sword in the center of a town named
the Bernia Village , thus preventing the town from making the Bernia Ale , the primary source of income . After innumerable unsuccessful attempts by the
villagers to remove the sword , which blocked the water source , Meliodas easily removes the object . A celebration is held at the Boar Hat , and Meliodas is
hailed as a savior of the Bernia Village . Gilthunder , wanting to confirm whether the removal of his sword was an accident or not , throws a spear imbued with
his power towards the town . However , Meliodas easily stops and throws the spear back , destroying Fort Solgales . Meliodas , Elizabeth and Hawk decide to
proceed to the Forest of White Dreams .
</item 5>

<item 6>
List of The Seven Deadly Sins episodes
14 `` A Reader of Books '' `` Hon o Yomu Hito '' ( 本 を 読む ひと ) January 18 , 2015 News about several sightings of an Armor Giant somewhere in Ordan Forest
reaches Helbram , who quickly sends Dawn Roar , an elite group of Holy Knights , to search for the Armor Giant . Meanwhile , Guila visits her younger brother
Zeal , and she later kills three thugs who bullied him for his spare change . Meliodas and his friends split up in the nearby village . Elizabeth and Hawk
encounter a boy named Alan , who is looking for some glue to repair armor . Upon hearing the low growls that echo in the forest , Meliodas , Ban and King find
the Armor Giant being surrounded by Dawn Roar , but Meliodas , Ban and King are no match against Dawn Roar . Just as it seems that the Armor Giant is about to
be slain , Alan intercepts and reveals himself as Gowther , the Goat 's Sin of Lust .
</item 6>

<item 7>
List of The Seven Deadly Sins episodes
Title Original air date `` The Seven Deadly Sins '' `` Nanatsu no Taizai '' ( 七 つの 大罪 ) October 5 , 2014 Elizabeth Liones , the third princess of the Kingdom of
Liones , is on a mission to find the Seven Deadly Sins , a group of extremely powerful but dangerous group of Holy Knights who are now wanted criminals for
supposedly betraying the kingdom . She finds Meliodas , the owner of a bar named the Boar Hat , accompanied by his pet companion Hawk , a talking pig . When
attacked by apprentice Holy Knight Twigo , Meliodas quickly overcomes the opponent , but reveals his identity in the process as the Dragon 's Sin of Wrath and
the captain of the Seven Deadly Sins . Meliodas and Hawk join Elizabeth on her journey to find the other Deadly Sins in order to defeat the Holy Knights , who
have orchestrated a coup d'état to overthrow the king .
</item 7>

<item 8>
List of The Seven Deadly Sins episodes
Meanwhile , Great Holy Knight Hendrickson summons Jericho and Twigo underground , offering them blood from the corpse of a red demon as a means of enhancing
their strength . Twigo explodes after drinking the blood , but Jericho manages to survive the excruciating experience . 10 `` The Vaizel Fighting Festival '' ``
Baizeru Kenka Matsuri '' ( バイゼル 喧嘩 祭り ) December 7 , 2014 The fighting festival starts with an elimination round that results in eight contestants left standing
. The first round of the quarterfinals is Holy Knight Griamore versus `` Matrona '' , in which Matrona manages to break Griamore 's barrier and send him flying
. Matrona is revealed to be a shrunken Diane wearing Elizabeth 's clothing . Diane and Elizabeth previously encountered a giant mushroom called a Chicken -
Matango that shrunk them both when it felt threatened . The second round is Holy Knight Hauser versus three - time champion Taizoo , in which the former defeats
the latter with one punch .
</item 8>

<item 9>
List of The Seven Deadly Sins episodes
It is realized that Dale was one of Hendrickson 's failed demon experiments . 16 `` The Legends , Provoked '' `` Karitaterareru Densetsu - tachi '' ( 駆り立て られる
伝説 たち ) February 1 , 2015 Gowther is welcomed by the others into their group , but he soon finds out the true secrets behind them by delving deep into their
memories and emotions . Meanwhile , Hendrickson and Helbram have the hilt of Meliodas 's sword in possession , in which they plan to use it as a fragment of a
ritual relic , known as the Coffin of Eternal Darkness , to resurrect the red demon race as a means to start a holy war . At the Boar Hat , Holy Knight Vivian
suddenly appears and kidnaps Elizabeth and Hawk . Diane throws Meliodas , Ban and Gowther toward the Kingdom of Liones , where the three are bombarded by an
army of Holy Knights on the north side of the castle .
</item 9>

<item 10>
List of The Seven Deadly Sins episodes
15 `` Unholy Knight '' `` Anhōryi Naito '' ( アンホーリィ ・ ナイト ) January 25 , 2015 Gowther gives the head of the Armor Giant to the members of Dawn Roar in order to
convince them to withdraw from battle . However , the demon breaks through the armor and attacks Meliodas , Ban , King and Gowther . Meliodas lowers his guard
upon noticing a Holy Knight merged into the demon 's chest , but Gowther uses his Sacred Treasure , the Twin Bow Herritt , to stop the demon . Meanwhile , Cain
visits Elizabeth in the Boar Hat , where he tells her the story of Liz , a knight from an enemy kingdom who became Meliodas 's past lover after he saved her
from being sentenced to death . Ban gouges out the heart of the Holy Knight , recognized as Guila 's father Dale , yet the demon still remains alive . Elizabeth
rushes to Meliodas and gives him Liz 's sword left behind , which allows him to destroy the demon . It is realized that Dale was one of Hendrickson 's failed
demon experiments .
</item 10>

<item 11>
List of The Seven Deadly Sins episodes
Things return to normal inside the kingdom , and a festival is held at night . The next day , Elizabeth joins Meliodas , Hawk , Diane , Ban , King , Gowther and
Merlin in finding the last member of the Seven Deadly Sins , Escanor , the Lion 's Sin of Pride . The Seven Deadly Sins : signs of Holy war ( edit ) No . Title
Original air date `` The Dark Dream Begins '' `` Kuroki Yume no Hajimari '' ( 黒き 夢 の はじまり ) August 28 , 2016 Elizabeth Liones goes to the Boar Hat , where all
her friends are still asleep following the festival . After Elizabeth is greeted by Hawk outside , Meliodas introduces her to a meat pie made with vegetables
that looks like Hawk , but it turns out to be unfit for human consumption . Meliodas has the idea of using pork as the main ingredient , which causes Hawk to
make haste out of the bar . Meliodas comes up with a contest for his friends , in which he will obey any order for a day from whoever catches Hawk first .
</item 11>

<item 12>
List of The Seven Deadly Sins episodes
A second OVA composed of nine humorous shorts was shipped with the limited edition of the sixteenth volume of the manga , released on August 12 , 2015 . The
first The Seven Deadly Sins anime series was licensed for English release by Netflix as its second exclusive anime , following their acquisition of Knights of
Sidonia . All 24 episodes were released on November 1 , 2015 in both subtitled or English dub formats . The Seven Deadly Sins Revival of The Commandments first
opening theme song titled Howling is a collaboration between Flow and Granrodeo and first ending theme song is Beautiful performed by Anly . Contents ( hide ) 1
Episode list 1.1 The Seven Deadly Sins 1.2 The Seven Deadly Sins : Signs of Holy War 1.3 The Seven Deadly Sins : Revival of The Commandments 2 OVAs 3 References
Episode list ( edit ) The Seven Deadly Sins ( edit ) No .
</item 12>

<item 13>
List of The Seven Deadly Sins episodes
The round of the finals is Diane versus Meliodas , while Guila and Jericho are making their way towards Vaizel . 12 `` Bloodcurdling Cannon '' `` Senritsu no
Kanon '' ( 戦慄 の カノン ) December 21 , 2014 Guila and Jericho interrupt the tournament and cause terror upon the merchant town . King subdues Guila and Jericho
after Meliodas and Ban are defeated by them , but King is later overwhelmed by Holy Knight Helbram , who was disguised as tournament referee Love Helm .
Meanwhile , Elizabeth returns to her normal size and stumbles upon her elder sister Veronica Liones , who scolds Elizabeth for being involved with Meliodas .
Veronica then traps Meliodas inside Goddess Amber , a stone specifically made to seal demonic beings . Elizabeth runs away with Meliodas 's sword and Goddess
Amber , while Griamore temporarily restrains Guila and Jericho . Veronica catches up to Elizabeth and shields her from an explosion made by Guila , which causes
Veronica to pass away .
</item 13>

<item 14>
List of The Seven Deadly Sins episodes
In the present , King manages to defeat Helbram , who is finally able to rest in peace and atone for his grudge against humans . Meanwhile , after Arthur is
overwhelmed by Hendrickson , Meliodas jumps in the scene . 20 `` The Courage Charm '' `` Yūki no Majinai '' ( 勇気 の まじない ) March 1 , 2015 Gilthunder leaves
Dreyfus to fight Meliodas alone , while Hendrickson deals with Arthur and ultimately defeats him . Meanwhile , Elizabeth wakes up in a chamber and finds her
father , King Bartra Liones . Meliodas then finds himself outmatched against Gilthunder , Hendrickson and Vivian . At the same time , Margaret decides to take
her own life by jumping off a castle tower . Margaret and Gilthunder are both released from their curse in the form of monsters , thanks to Meliodas . While
Margaret is thus saved from falling , Hendrickson tries to finish Meliodas off , but Gilthunder stands in the way and knocks down Hendrickson at full force .
</item 14>

<item 15>
List of The Seven Deadly Sins episodes
However , Hawk manages to outsmart them due to his small size . Hawk returns to the Boar Hat and eats food scraps made by Ban , who is declared the winner as a
result . At night , Meliodas takes Elizabeth back to the palace while also assuring that his purpose in life is to protect her . Meliodas then goes to the
catacombs to see the Horn of Cernunnos . When the goddess vessel taunts him for his reputation as a demon , Meliodas destroys the Horn of Cernunnos in
retaliation . `` Our Fighting Festival '' `` Futari no Ken'ka Matsuri '' ( 二 人 の 喧嘩 祭り ) September 4 , 2016 Ban walks up to a mountaintop to finally settle
matters with Meliodas , but the former is surprised to see Elizabeth and Hawk as well as the other members of the Seven Deadly Sins and the Holy Knights as part
of an audience . Merlin casts a gigantic cubic barrier around Meliodas and Ban in order for the spectators to safely watch the fight .
</item 15>

<item 16>
List of The Seven Deadly Sins episodes
However , Arthur Pendragon , the young king of Camelot , has approached the south side of the castle with his own army . 17 `` The First Sacrifice '' `` Saisho
no Gisei '' ( 最初 の 犠牲 ) February 8 , 2015 Hendrickson tries to convince Arthur to leave the castle , but to no avail . Instead , Hendrickson escorts Arthur
inside the castle and suddenly engages him in battle . Meanwhile , Elizabeth and Hawk are teleported inside the dungeon of the castle , and they try to find a
way out . Meliodas , Ban and Gowther manage to defeat the army and sneak inside a town of the kingdom , while King summons his black hound Oslow to use its
mouth to teleport Diane inside the castle . However , Diane is attacked by Guila , Jericho , Gilthunder , Hauser , Helbram and Great Holy Knight Dreyfus . Diane
tries to defend herself , but Dreyfus overpowers her with an attack that sends her crashing onto the town streets .
</item 16>

<item 17>
Your Lie in April
! ! ( 2015 ) The Idolmaster Cinderella Girls : 2nd Season ( 2015 ) The Asterisk War ( 2015 -- 2016 ) Subete ga F ni Naru ( 2015 ) 2016 -- present Erased ( 2016
) Fairy Tail Zero ( 2016 ) Grimgar of Fantasy and Ash ( 2016 ) Ace Attorney ( 2016 -- 2018 ) B - Project : Kodō * Ambitious ( 2016 ) Qualidea Code ( 2016 ) The
Seven Deadly Sins : Signs of Holy War ( 2016 ) Persona 5 : The Animation - The Day Breakers - ( 2016 ) WWW. Working ! ! ( 2016 ) Uta no Prince - sama : Maji
Love Legend Star ( 2016 ) Occultic ;
</item 17>

<item 18>
List of The Seven Deadly Sins episodes
When Elizabeth calls out for Meliodas , he emerges from within Goddess Amber with a darker side to him . 13 `` The Angel of Destruction '' `` Hakai no Shito ''
( 破壊 の 使徒 ) January 11 , 2015 With his true power finally shown , Meliodas clashes with Helbram , who takes note on how Meliodas hones his dark abilities .
After managing to defeat Meliodas , Helbram steals Meliodas 's sword . Ban takes Elizabeth , Hawk and King to safety , while Diane returns to her normal size
and wields Gideon with attacks that crumble the earth , forcing Helbram to retreat with Guila and Jericho in tow . Elizabeth embraces Meliodas after he is
rescued by Diane , later lamenting the death of Veronica . Ban and King express their motives behind taking back the kingdom . With his sword now stolen ,
Meliodas vows to end the ongoing war once and for all .
</item 18>

<item 19>
List of The Seven Deadly Sins episodes
Vivian tries to trap Meliodas , Gilthunder , Margaret and Arthur in illusionary places , but Merlin , the Boar 's Sin of Gluttony , makes her first appearance
and breaks the spell . 21 `` The Looming Threat '' `` Ima , Soko ni Semaru Kyōi '' ( 今 、 そこ に せまる 脅威 ) March 8 , 2015 Hawk finds Ban in the catacombs underneath
the kingdom , where Ban makes contact with a goddess vessel through the Horn of Cernunnos . Ban is granted the request of resurrecting Elaine , but only with
the condition that he kills Meliodas . Meanwhile , Meliodas , Merlin , Gilthunder , Margaret and Arthur enter the chamber where Elizabeth and Bartra are being
held captive . Merlin takes Arthur and Bartra to Camelot to safety , but Hendrickson soon causes an explosion in the chamber , showing himself embedded in
darkness and causing terror in the town with the experimented Holy Knights turned into demons .
</item 19>

<item 20>
List of The Seven Deadly Sins episodes
`` Revival of the Demon Clan '' `` Majin - zoku Fukkatsu '' ( 魔神 族 復活 ) January 13 , 2018 After the defeat of demonized Hendrickson , The Seven Deadly Sins are
commended for their bravery and courage by King Bartra . However , just before the ceremony , Ban and King left the group . Earlier , Ban tells Meliodas that he
will leave the group . As Ban leaves the Boar Hat Bar , King sees him and asks where he is going . Ban tells King that he wants to go to the Fairy King Forest .
King then accompanies Ban on their journey . Meanwhile , it reveals that Hendricksen has survived that assault from the Sins and he is shocked upon seeing
Dreyfus alive . Dreyfus then summons the Commandments , ten demonized warriors with the intent of destroying the Sins .
</item 20>
=== END ITEM id=54a2cb9e4eaff713 ===
