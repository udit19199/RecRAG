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

=== ITEM id=3a66d033bb22d4dc ===
Gold sentences and facts:
Sentence 0: Name Age Hometown Boarded Destination Lifeboat Body Allen , Miss Elizabeth Walton 29 St. Louis , Missouri , US Southampton St. Louis , Missouri , US Allison , Mr. Hudson Joshua Creighton 30 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada 135 and chauffeur , Mr. George Swane , 19 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada 294 and cook , Miss Amelia Mary `` Mildred '' Brown 18 London , England , UK Southampton Montreal , Quebec , Canada 11 Allison , Mrs. Bessie Waldo ( née Daniels ) 25 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada and maid , Miss Sarah Daniels 33 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada 8 Allison , Miss Helen Loraine Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada Allison , Master Hudson Trevor 0.11 ! 11 mo . Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada 11 and nurse , Miss Alice Catherine Cleaver 22 London , England , UK Southampton Montreal , Quebec , Canada 11 Anderson , Mr. Harry 47 New York City , New York , US Southampton New York City , New York , US Andrews , Miss Kornelia Theodosia 62 Hudson , New York , US Cherbourg Hudson , New York , US 10 Andrews , Mr. Thomas 39 Belfast , Ireland , UK Belfast New York City Appleton , Mrs. Charlotte Lane ( née Lamson ) 53 New York City Southampton New York City Artagaveytia , Mr. Ramon 71 Buenos Aires , Argentina Cherbourg New York City 22 Astor , Colonel John Jacob IV 47 New York City Cherbourg New York City 124 Astor , Mrs. Madeleine Talmage ( née Force ) 18 New York City Cherbourg New York City and maid , Miss Rosalie Bidois 46 New York City Cherbourg New York City and nurse , Miss Caroline Louise Endres 39 New York City Cherbourg New York City Aubart , Mrs. Léontine Pauline 24 Paris , France Cherbourg New York City 9 and maid , Miss Emma Sägesser 24 Paris , France Cherbourg New York City 9 Barkworth , Mr. Algernon Henry Wilson 47 Hessle , East Yorkshire , England , UK Southampton New York City Baumann , Mr. John D . 60 New York City Cherbourg New York City Baxter , Mrs. Hélène ( née de Lanaudière - Chaput ) 50 Montreal , Quebec , Canada Cherbourg Montreal , Quebec , Canada 6 Baxter , Mr. Quigg Edmond 24 Montreal , Quebec , Canada Cherbourg Montreal , Quebec , Canada Beattie , Mr. Thomson 36 Fergus , Ontario , Canada Southampton Fergus , Ontario , Canada 331 Beckwith , Mr. Richard Leonard 37 New York City Southampton New York City 5 Beckwith , Mrs. Sallie ( née Monypeny ) 46 New York City Southampton New York City 5 Behr , Mr. Karl Howell 26 New York City Cherbourg New York City 5 Birnbaum , Mr. Jakob 24 Antwerp , Belgium Cherbourg San Francisco , California , US 148 Bishop , Mr. Dickinson H. `` Dick '' 25 Dowagiac , Michigan , US Cherbourg Dowagiac , Michigan , US 7 Bishop , Mrs. Helen ( née Walton ) 19 Dowagiac , Michigan , US Cherbourg Dowagiac , Michigan , US 7 Björnström - Steffanson , Mr. Mauritz Håkan 28 Stockholm , Sweden Southampton Washington , D.C. , US Blackwell , Mr. Stephen Weart 45 Trenton , New Jersey , US Southampton Trenton , New Jersey , US Blank , Mr. Henry 39 Glen Ridge , New Jersey , US Cherbourg Glen Ridge , New Jersey , US 7 Bonnell , Miss Elizabeth 61 Youngstown , Ohio , US Southampton Youngstown , Ohio , US 8 Bonnell , Miss Caroline 30 Youngstown , Ohio , US Southampton Youngstown , Ohio , US 8 Borebank , Mr. John James 42 London , England , UK Southampton Toronto , Ontario , Canada Bowerman , Miss Elsie Edith 22 St. Leonards - on - Sea , East Sussex , England , UK Southampton New York City 6 Brady , Mr. John Bertram 41 Pomeroy , Washington , US Southampton Pomeroy , Washington , US Brandeis , Mr. Emil 48 Omaha , Nebraska , US Cherbourg Omaha , Nebraska , US 208 Brereton , Mr. George Andrew ( alias George A. Brayton ) 37 Los Angeles , US Southampton Los Angeles , California , US 9 Brewe , Dr. Arthur Jackson 45 Philadelphia , Pennsylvania , US Cherbourg Philadelphia , Pennsylvania , US Brown , Mrs. Caroline Lane ( née Lamson ) 59 Belmont , Massachusetts , US Southampton Belmont , Massachusetts , US Brown , Mrs. Margaret ( née Tobin ) 44 Denver , Colorado , US Cherbourg Denver , Colorado , US 6 Bucknell , Mrs. Emma Eliza ( née Ward ) 59 Philadelphia , Pennsylvania , US Cherbourg Philadelphia , Pennsylvania , US 8 and maid , Miss Albina Bazzani 36 Philadelphia , Pennsylvania , US Cherbourg Philadelphia , Pennsylvania , US 8 Butt , Major Archibald Willingham 46 Washington , D.C. , US Southampton Washington , D.C. , US Calderhead , Mr. Edward Pennington 42 New York City Southampton New York City 5 Candee , Mrs. Helen Churchill ( née Hungerford ) 53 Washington , D.C. , US Cherbourg Washington , D.C. , US 6 Cardeza , Mrs. Charlotte Wardle ( née Drake ) 58 Germantown , Pennsylvania , US Cherbourg Germantown , Pennsylvania , US and maid , Miss Annie Moore Ward 38 Germantown , Pennsylvania , US Cherbourg Germantown , Pennsylvania , US Cardeza , Mr. Thomas Drake Martinez 36 Germantown , Pennsylvania , US Cherbourg Germantown , Pennsylvania , US and valet , Mr. Gustave J. Lesueur 35 Germantown , Pennsylvania , US Cherbourg Germantown , Pennsylvania , US Carlsson , Mr. Frans Olof 33 New York City Southampton New York City Carrau , Mr. Francisco M . 31 Montevideo , Uruguay Southampton Montevideo , Uruguay Carrau , Mr. José Pedro 17 Montevideo , Uruguay Southampton Montevideo , Uruguay Carter , Mr. William Ernest 36 Bryn Mawr , Pennsylvania , US Southampton Bryn Mawr , Pennsylvania , US and valet , Mr. Alexander Cairns 28 Bryn Mawr , Pennsylvania , US Southampton Bryn Mawr , Pennsylvania , US and chauffeur , Mr. Charles Augustus Aldworth 30 Bryn Mawr , Pennsylvania , US Southampton Bryn Mawr , Pennsylvania , US Carter , Mrs. Lucile ( née Polk ) 36 Bryn Mawr , Pennsylvania , US Southampton Bryn Mawr , Pennsylvania , US and maid , Miss Auguste Serreplan 30 Bryn Mawr , Pennsylvania , US Southampton Bryn Mawr , Pennsylvania , US Carter , Miss Lucile Polk 13 Bryn Mawr , Pennsylvania , US Southampton Bryn Mawr , Pennsylvania , US Carter , Master William Thornton II 11 Bryn Mawr , Pennsylvania , US Southampton Bryn Mawr , Pennsylvania , US Case , Mr. Howard Brown 49 Ascot , Berkshire , England , UK Southampton Rochester , New York , US Cassebeer , Mrs. Eleanor Genevieve ( née Fosdick ) 36 New York City Cherbourg New York City 5 Cavendish , Mr. Tyrell William 36 London , England , UK Southampton New York City 172 Cavendish , Mrs. Julia Florence ( née Siegel ) 25 London , England , UK Southampton New York City 6 and maid , Miss Ellen `` Nellie '' Barber 26 London , England , UK Southampton New York City 6 Chaffee , Mr. Hubert Fuller 46 Amenia , North Dakota , US Southampton Amenia , North Dakota , US Chaffee , Mrs. Carrie Constance ( née Toogood ) 47 Amenia , North Dakota , US Southampton Amenia , North Dakota , US Chambers , Mr. Norman Campbell 27 New York City Southampton New York City 5 Chambers , Mrs. Bertha ( née Griggs ) 32 New York City Southampton New York City 5 Cherry , Miss Gladys 30 London , England , UK Southampton Vancouver , British Columbia , Canada 8 Chevré , Mr. Paul Romaine Marie Léonce 45 Paris , France Cherbourg Ottawa , Ontario , Canada 7 Chibnall , Mrs. Edith Martha Bowerman ( née Barber ) 48 St. Leonards - on - Sea , East Sussex , England , UK Southampton New York City 6 Chisholm , Mr. Roderick Robert Crispin 40 Belfast , Ireland , UK Belfast New York City Clark , Mr. Walter Miller 27 Los Angeles , California , US Cherbourg Los Angeles , California , US Clark , Mrs. Virginia Estelle ( née McDowell ) 26 Los Angeles , California , US Cherbourg Los Angeles , California , US Clifford , Mr. George Quincy 40 Stoughton , Massachusetts , US Southampton Stoughton , Massachusetts Colley , Mr. Edward Pomeroy 37 Dublin , Ireland , UK Southampton Vancouver , British Columbia , Canada Compton , Mrs. Mary Eliza ( née Ingersoll ) 64 Lakewood , New Jersey , US Cherbourg Lakewood , New Jersey , US 14 Compton , Miss Sara Rebecca 39 Lakewood , New Jersey , US Cherbourg Lakewood , New Jersey , US 14 Compton , Mr. Alexander Taylor Jr . 37 Lakewood , New Jersey , US Cherbourg Lakewood , New Jersey , US Cornell , Mrs. Malvina Helen ( née Lamson ) 55 New York City Southampton New York City Crafton , Mr. John Bertram 59 Roachdale , Indiana , US Southampton Roachdale , Indiana , US Crosby , Captain Edward 70 Milwaukee , Wisconsin , US Southampton Milwaukee , Wisconsin , US 269 Crosby , Mrs. Catherine Elizabeth ( née Halstead ) 64 Milwaukee , Wisconsin , US Southampton Milwaukee , Wisconsin , US 7 Crosby , Miss Harriette Rebecca 39 Milwaukee , Wisconsin , US Southampton Milwaukee , Wisconsin , US 7 Cumings , Mr. John Bradley 39 New York City Cherbourg New York City Cumings , Mrs. Florence Briggs ( née Thayer ) 35 New York City Cherbourg New York , US Daly , Mr. Peter Dennis 51 Lima , Peru Southampton Lima , Peru Daniel , Mr. Robert Williams 27 Philadelphia , Pennsylvania , US Southampton Philadelphia , Pennsylvania , US Davidson , Mr. Thornton 31 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada Davidson , Mrs. Orian ( née Hays ) 27 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada Dick , Mr. Albert Adrian 31 Calgary , Alberta , Canada Southampton Calgary , Alberta , Canada Dick , Mrs. Vera ( née Gillespie ) 17 Calgary , Alberta , Canada Southampton Calgary , Alberta , Canada Dineston , Mrs. Nancy May Bowles 28 London , England , UK Southampton New York City , USA Dineston , George Samuel 30 London , England , UK Southampton New York City , USA Dodge , Dr. Washington 52 San Francisco , California , US Southampton San Francisco , California , US 13 Dodge , Mrs. Ruth ( née Vidaver ) 34 San Francisco , California , US Southampton San Francisco , California , US 5 Dodge , Master Washington , Jr . San Francisco , California , US Southampton San Francisco , California , US 5 Douglas , Mr. Walter Donald 50 Minneapolis , Minnesota , US Cherbourg Minneapolis , Minnesota , US 62 Douglas , Mrs. Mahala ( née Dutton ) 48 Minneapolis , Minnesota , US Cherbourg Minneapolis , Minnesota , US and maid , Miss Berthe Leroy 27 Minneapolis , Minnesota , US Cherbourg Minneapolis , Minnesota , US Douglas , Mrs. Mary Hélène ( née Baxter ) 27 Montreal , Quebec , Canada Cherbourg Montreal , Quebec , Canada 6 Duff Gordon , Sir Cosmo Edmund 49 London , England , UK Cherbourg New York City Duff Gordon , Lucy Christiana , Lady ( née Sutherland ) 48 London , England , UK Cherbourg New York City and secretary , Miss Laura Mabel Francatelli 31 London , England , UK Cherbourg New York City Dulles , Mr. William Crothers 39 Philadelphia , Pennsylvania , US Cherbourg Philadelphia , Pennsylvania , US 133 Eustis , Miss Elizabeth Mussey 54 Brookline , Massachusetts , US Cherbourg Brookline , Massachusetts , US Evans , Miss Edith Corse 36 New York City Cherbourg New York City Flegenheim , Mrs. Antoinette ( née Wendt ) 48 New York City Cherbourg New York City 7 Flynn , Mr. John Irwin 36 Brooklyn , New York , US Southampton Brooklyn , New York , US 5 Foreman , Mr. Benjamin Laventall 30 New York City Southampton New York City Fortune , Mr. Mark 64 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada Fortune , Mrs. Mary ( née McDougald ) 60 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada 10 Fortune , Miss Ethel Flora 28 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada 10 Fortune , Miss Alice Elizabeth 24 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada 10 Fortune , Miss Mabel Helen 23 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada 10 Fortune , Mr. Charles Alexander 19 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada Franklin , Mr. Thomas Parnham 37 London , England , UK Southampton New York City Frauenthal , Dr. Henry William 49 London , England , UK Southampton New York City 5 Frauenthal , Mrs. Clara ( née Heinsheimer ) 42 London , England , UK Southampton New York City 5 Frauenthal , Mr. Isaac Gerald 43 London , England , UK Southampton New York City 5 Frölicher , Mr. Maximilian Josef 60 Zürich , Switzerland Cherbourg New York City 5 Frölicher , Mrs. Margaretha Emerentia ( née Stehli ) 48 Zürich , Switzerland Cherbourg New York City 5 Frölicher - Stehli , Miss Hedwig Margaritha 22 Zürich , Switzerland Cherbourg New York City 5 Futrelle , Mr. Jacques Heath 37 Scituate , Massachusetts , US Southampton Scituate , Massachusetts , US Futrelle , Mrs. Lily May ( née Peel ) 35 Scituate , Massachusetts , US Southampton Scituate , Massachusetts , US Gee , Mr. Arthur H . 47 St. Annes - on - Sea , Lancashire , England , UK Southampton Mexico City , Mexico 275 Gibson , Mrs. Pauline Caroline ( née Boeson ) 44 New York City Cherbourg New York City 7 Gibson , Miss Dorothy Winifred 22 New York City Cherbourg New York City 7 Goldenberg , Mr. Samuel L . 47 Paris , France Cherbourg New York City 5 Goldenberg , Mrs. Nella ( née Wiggins ) 40 Paris , France Cherbourg New York City 5 Goldschmidt , Mr. George B . 71 New York City Cherbourg New York City Gracie IV , Colonel Archibald 53 Washington , D.C. , US Southampton Washington , D.C. , US Graham , Mr. George Edward 38 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada 147 Graham , Mrs. Edith Ware ( née Junkins ) 59 Greenwich , Connecticut , US Southampton Greenwich , Connecticut , US Graham , Miss Margaret Edith 19 Greenwich , Connecticut , US Southampton Greenwich , Connecticut , US and governess , Miss Elizabeth Weed Shutes 40 Greenwich , Connecticut , US Southampton Greenwich , Connecticut , US Greenfield , Mrs. Blanche ( née Strouse ) 45 New York City Cherbourg New York City 7 Greenfield , Mr. William Bertram 23 New York City Cherbourg New York City 7 Guggenheim , Mr. Benjamin 46 Paris , France Cherbourg New York City and valet , Mr. Victor Giglio 24 Paris , France Cherbourg New York City and chauffeur , Mr. René Pernot 39 Paris , France Cherbourg New York City Harder , Mr. George Achilles 25 New York City Cherbourg New York City 5 Harder , Mrs. Dorothy ( née Annan ) 21 New York City Cherbourg New York City 5 Harper , Mr. Henry Sleeper 48 New York City Cherbourg New York City and dragoman , Mr. Hammad Hassab 27 Cairo , Egypt Cherbourg New York City Harper , Mrs. Myna ( née Haxtun ) 49 New York City Cherbourg New York City Harris , Mr. Henry Birkhardt 45 New York City Southampton New York City Harris , Mrs. Irene ( née Wallach ) 35 New York City Southampton New York City Hawksford , Mr. Walter James 45 Kingston , Surrey , England , UK Southampton New York City Hays , Mr. Charles Melville 55 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada 307 and clerk , Mr. Vivian Ponsonby Payne 22 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada Hays , Mrs. Clara Jennings ( née Grigg ) 52 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada and maid , Miss Mary Anne Perreault 33 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada Hays , Miss Margaret Bechstein 24 New York City Cherbourg New York City 7 Head , Mr. Christopher 42 Chelsea , London , England , UK Southampton New York City Hilliard , Mr. Herbert Henry 44 Brighton , Massachusetts , US Southampton Brighton , Massachusetts , US Hipkins , Mr. William Edward 55 Birmingham , West Midlands , England , UK Southampton New York City Hippach , Mrs. Ida Sophia ( née Fischer ) 44 Chicago , Illinois , US Cherbourg Chicago , Illinois , US Hippach , Miss Jean Gertrude 17 Chicago , Illinois , US Cherbourg Chicago , Illinois , US Hogeboom , Mrs. Anna Louisa ( née Andrews ) 51 Hudson , New York , US Cherbourg Hudson , New York , US 10 Holverson , Mr. Alexander Oskar 42 New York City Southampton New York City 38 Holverson , Mrs. Mary Aline ( née Towner ) 35 New York City Southampton New York City 8 Homer , Mr. Harry ( alias E. Haven ) 40 Indianapolis , Indiana , US Southampton Indianapolis , Indiana , US 15 Hoyt , Mr. Frederick Maxfield 35 New York City Southampton Stamford , Connecticut , US Hoyt , Mrs. Jane Anne ( née Forby ) 31 New York City Southampton Stamford , Connecticut , US Hoyt , Mr. William Fisher 42 New York City Cherbourg New York City 14 Isham , Miss Ann Elizabeth 50 Chicago , Illinois , US Cherbourg Chicago , Illinois , US Ismay , Mr. Joseph Bruce 49 Liverpool , Merseyside , England , UK Southampton New York City and valet , Mr. John Richard Fry 39 Liverpool , Merseyside , England , UK Southampton New York City and secretary , Mr. William Henry Harrison 45 Wallasey , Merseyside , England , UK Southampton New York City 110 Johnson , Mrs. Madeline Eliza ( née Austin ) 40 London , England , UK Southampton New York , New York , US 6 Johnson ( later changed to Langston ) , Mr. Samuel James 10 London , England , UK Southampton New York , New York , US Jones , Mr. Charles Cresson 46 Bennington , Vermont , US Southampton Bennington , Vermont , US 80 Julian , Mr. Henry Forbes 50 Torquay , Devon , England , UK Southampton San Francisco , US Kent , Mr. Edward Austin 58 Buffalo , New York , US Cherbourg Buffalo , New York , US 258 Kenyon , Mr. Frederick R . 41 Pittsburgh , Pennsylvania , US Southampton Pittsburgh , Pennsylvania , US Kenyon , Mrs. Marion ( née Stauffer ) 31 Pittsburgh , Pennsylvania , US Southampton Pittsburgh , Pennsylvania , US 8 Kimball , Mr. Edwin Nelson Jr . 42 Boston , Massachusetts , US Southampton Boston , Massachusetts , US 5 Kimball , Mrs. Gertrude ( née Parsons ) 45 Boston , Massachusetts , US Southampton Boston , Massachusetts , US 5 Klaber , Mr. Herman 45 Portland , Oregon , US Southampton Portland , Oregon , US Langston , Ms. Maxine Jane 25 Duncansville , Pennsylvania , US Southampton Duncansivlle , Pennsylvania , US Lambert - Williams , Mr. Fletcher Fellows 43 London , England , UK Southampton Newark , New Jersey , US Leader , Dr. Alice ( née Farnham ) 49 New York City Southampton New York City 8 Leslie , Lucy Noël Martha , Countess of Rothes ( née Dyer - Edwardes ) 27 Vancouver , British Columbia , Canada Southampton Vancouver , British Columbia , Canada 8 and maid , Miss Roberta Elizabeth Mary `` Cissy '' Maioni 20 Vancouver , British Columbia , Canada Southampton Vancouver , British Columbia , Canada 8 Lewy , Mr. Ervin G . 31 Chicago , Illinois , US Cherbourg Chicago , Illinois , US Lindeberg - Lind , Mr. Erik Gustav ( alias Edward Lingrey ) 42 Jordanstorp , Södermanland , Sweden Southampton New York City Lindström , Mrs. Sigrid ( née Posse ) 55 Stockholm , Sweden Cherbourg New York City 6 Lines , Mrs. Elizabeth Lindsey ( née James ) 50 Paris , France Cherbourg Hanover , New Hampshire , US 9 Lines , Miss Mary Conover 16 Paris , France Cherbourg Hanover , New Hampshire , US 9 Long , Mr. Milton Clyde 29 Springfield , Massachusetts , US Southampton Springfield , Massachusetts , US 126 Longley , Miss Gretchen Fiske 21 Hudson , New York , US Cherbourg Hudson , New York , US 10 Loring , Mr. Joseph Holland 30 London , England , UK Southampton New York City Madill , Miss Georgette Alexandra 16 St. Louis , Missouri , US Southampton St. Louis , Missouri , US Maguire , Mr. John Edward 30 Brockton , Massachusetts , US Southampton Brockton , Massachusetts , US Maréchal , Mr. Pierre , Sr . 28 Paris , France Cherbourg New York City 7 Marvin , Mr. Daniel Warner 18 New York City Southampton New York City Marvin , Mrs. Mary Graham Carmichael ( née Farquarson ) 18 New York City Southampton New York City 10 Mayné , Miss Bertha Antonine 24 Brussels , Belgium Cherbourg Montreal , Quebec , Canada 6 McCaffry , Mr. Thomas Francis 46 Vancouver , British Columbia , Canada Southampton Vancouver , British Columbia , Canada 292 McCarthy , Mr. Timothy J . 54 Dorchester , Massachusetts , US Southampton Dorchester , Massachusetts , US 175 McGough , Mr. James Robert 35 Philadelphia , Pennsylvania , US Southampton Philadelphia , Pennsylvania , US 7 Meyer , Mr. Edgar Joseph 28 New York City Cherbourg New York City Meyer , Mrs. Leila ( née Saks ) 25 New York City Cherbourg New York City 6 Millet , Mr. Francis Davis 65 East Bridgewater , Massachusetts , US Cherbourg East Bridgewater , Massachusetts , US 249 Minahan , Dr. William Edward 44 Fond du Lac , Wisconsin , US Southampton Fond du Lac , Wisconsin , US 230 Minahan , Mrs. Lillian E. ( née Thorpe ) 37 Fond du Lac , Wisconsin , US Southampton Fond du Lac , Wisconsin , US 14 Minahan , Miss Daisy E . 33 Fond du Lac , Wisconsin , US Southampton Fond du Lac , Wisconsin , US 14 Mock , Mr. Philipp Edmund 30 New York City Cherbourg New York City 11 Molson , Mr. Harry Markland 55 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada Moore , Mr. Clarence Bloomfield 47 Washington , D.C. , US Southampton Washington , D.C. , US and valet , Mr. Charles Henry Harrington 37 Washington , D.C. , US Southampton Washington , D.C. , US Natsch , Mr. Charles 36 Brooklyn , New York , US Cherbourg Brooklyn , New York , US Newell , Mr. Arthur Webster 58 Lexington , Massachusetts , US Cherbourg Lexington , Massachusetts , US 122 Newell , Miss Madeleine 31 Lexington , Massachusetts , US Cherbourg Lexington , Massachusetts , US 6 Newell , Miss Marjorie Anne 23 Lexington , Massachusetts , US Cherbourg Lexington , Massachusetts , US 6 Newsom , Miss Helen Monypeny 19 New York City Southampton New York City 5 Nicholson , Mr. Arthur Ernest 64 Shanklin , Isle of Wight , England , UK Southampton New York City 263 Nourney , Mr. Alfred 20 Cologne , German Empire Cherbourg New York City 7 Omont , Mr. Alfred Fernand 29 Le Havre , France Cherbourg New York City 7 Ostby , Mr. Engelhart Cornelius 64 Providence , Rhode Island , US Southampton Providence , Rhode Island , US 234 Ostby , Miss Helene Ragnhild 22 Providence , Rhode Island , US Southampton Providence , Rhode Island , US 5 Ovies y Rodriguez , Mr. Servando José Florentino 36 Havana , Cuba Cherbourg Havana , Cuba 189 Parr , Mr. William Henry Marsh 29 Belfast , Ireland , UK Belfast New York City Partner , Mr. Austin 40 Tolworth , London , England , UK Southampton Toronto , Ontario , Canada 166 Pears , Mr. Thomas Clinton 29 Isleworth , London , England , UK Southampton New York City Pears , Mrs. Edith ( née Wearne ) 22 Isleworth , London , England , UK Southampton New York City 8 Peñasco y Castellana , Mr. Victor 24 Madrid , Spain Cherbourg New York City Peñasco y Castellana , Mrs. Maria Josefa ( née Perez de Soto y Vallejo ) 22 Madrid , Spain Cherbourg New York City 8 and maid , Doña Fermina Oliva y Ocana 39 Madrid , Spain Cherbourg New York City 8 Peuchen , Major Arthur Godfrey 52 Toronto , Ontario , Canada Southampton Toronto , Ontario , Canada 6 Porter , Mr. Walter Chamberlain 46 Worcester , Massachusetts , US Southampton Worcester , Massachusetts , US 207 Potter , Mrs. Lily Alexenia ( née Wilson ) 56 Philadelphia , Pennsylvania , US Cherbourg Philadelphia , Pennsylvania , US 7 Reuchlin , The Honourable Mr. Johan George 38 Rotterdam , The Netherlands Southampton New York City Rheims , Mr. George Alexander Lucien 36 Paris , France Southampton New York City Robert , Mrs. Elisabeth Walton ( née McMillan ) 43 St. Louis , Missouri , US Southampton St. Louis , Missouri , US and maid , Miss Emilie Kreuchen 29 St. Louis , Missouri , US Southampton St. Louis , Missouri , US Roebling , Mr. Washington Augustus II 31 Trenton , New Jersey , US Southampton Trenton , New Jersey , US Romaine , Mr. Charles Hallance ( alias C. Rolmane ) 45 New York City Southampton New York City 9 Rood , Mr. Hugh Roscoe 38 Seattle , Washington , US Southampton Seattle , Washington , US Rosenbaum , Miss Edith Louise 34 Paris , France Cherbourg Cincinnati , Ohio , US 11 Rosenshine , Mr. George ( alias George Thorne ) 46 New York City Cherbourg New York City 16 Ross , Mr. John Hugo 36 Winnipeg , Manitoba , Canada Southampton Winnipeg , Manitoba , Canada Rothschild , Mr. Martin 46 New York City Cherbourg New York City Rothschild , Mrs. Elizabeth Jane Anne ( née Barrett ) 54 New York City Cherbourg New York City 6 Rowe , Mr. Alfred G . 59 Liverpool , Merseyside , England , UK Southampton New York City 109 Ryerson , Mr. Arthur Larned 61 Cooperstown , New York , US Cherbourg Cooperstown , New York , US Ryerson , Mrs. Emily Maria ( née Borie ) 48 Cooperstown , New York , US Cherbourg Cooperstown , New York , US and maid , Miss Victorine Chaudanson 36 Cooperstown , New York , US Cherbourg Cooperstown , New York , US Ryerson , Miss Susan Parker `` Suzette '' 21 Cooperstown , New York , US Cherbourg Cooperstown , New York , US Ryerson , Miss Emily Borie 18 Cooperstown , New York , US Cherbourg Cooperstown , New York , US Ryerson , Master John Borie `` Jack '' 13 Cooperstown , New York , US Cherbourg Cooperstown , New York , US and governess , Miss Grace Scott Bowen 45 Cooperstown , New York , US Cherbourg Cooperstown , New York , US Saalfeld , Mr. Adolphe 47 Manchester , England , UK Southampton New York City Salomon , Mr. Abraham Lincoln 43 New York City Cherbourg New York City Schabert , Mrs. Emma ( née Mock ) 35 Hamburg , German Empire Southampton New York City 11 Seward , Mr. Frederic Kimber 34 New York City Southampton New York City 7 Silverthorne , Mr. Spencer Victor 35 St. Louis , Missouri , US Southampton St. Louis , Missouri , US 5 Silvey , Mr. William Baird 50 Duluth , Minnesota , US Cherbourg Duluth , Minnesota , US Silvey , Mrs. Alice ( née Munger ) 39 Duluth , Minnesota , US Cherbourg Duluth , Minnesota , US 11 Simonius - Blumer , Colonel Alfons 56 Basel , Switzerland Southampton New York City Sloper , Mr. William Thompson 28 New Britain , Connecticut , US Southampton New Britain , Connecticut , US 7 Smart , Mr. John Montgomery 56 Kildale , North Yorkshire , England , UK Southampton New York City Smith , Mr. James Clinch 56 Paris , France Cherbourg Long Island , New York , US Smith , Mr. Lucien Philip 24 Huntington , West Virginia , US Cherbourg Huntington , West Virginia , US Smith , Mrs. Mary Eloise ( née Hughes ) 18 Huntington , West Virginia , US Cherbourg Huntington , West Virginia , US 6 Smith , Mr. Richard William 57 Streatham , London , England , UK Southampton New York City Snyder , Mr. John Pillsbury 24 Minneapolis , Minnesota , US Southampton Minneapolis , Minnesota , US 7 Snyder , Mrs. Nellie ( née Stevenson ) 23 Minneapolis , Minnesota , US Southampton Minneapolis , Minnesota , US 7 Spedden , Mr. Frederic Oakley 45 Tuxedo Park , New York , US Cherbourg Tuxedo Park , New York , US Spedden , Mrs. Margaretta Corning ( née Stone ) 39 Tuxedo Park , New York , US Cherbourg Tuxedo Park , New York , US and maid , Miss Helen Alice Wilson 31 Tuxedo Park , New York , US Cherbourg Tuxedo Park , New York , US Spedden , Master Robert Douglas 6 Tuxedo Park , New York , US Cherbourg Tuxedo Park , New York , US and nurse , Miss Elizabeth Margaret Burns 41 Tuxedo Park , New York , US Cherbourg Tuxedo Park , New York , US Spencer , Mr. William Augustus 57 New York City Cherbourg New York City Spencer , Mrs. Marie Eugénie ( née Demougeot ) 45 New York City Cherbourg New York City 6 and maid , Miss Eugenie Elise Lurette 59 New York City Cherbourg New York City 6 Stähelin - Maeglin , Dr. Max 32 Basel , Switzerland Southampton New York City Stead , Mr. William Thomas 62 London , England , UK Southampton New York City Stengel , Mr. Charles Emil Henry 54 Newark , New Jersey , US Cherbourg Newark , New Jersey , US Stengel , Mrs. Annie May ( née Morris ) 44 Newark , New Jersey , US Cherbourg Newark , New Jersey , US 5 Stephenson , Mrs. Martha ( née Eustis ) 52 Paris , France Cherbourg Haverford , Pennsylvania , US Stewart , Mr. Albert A . 54 Cincinnati , Ohio , US Cherbourg Gallipolis , Ohio , US Stone , Mrs. Martha Evelyn ( née Stevens ) 62 New York City Southampton New York City 6 and maid , Miss Amelie `` Amelia '' Icard 38 New York City Southampton New York City 6 Straus , Mr. Isidor 67 New York City Southampton New York City 96 and valet , Mr. John Farthing 57 New York City Southampton New York City Straus , Mrs. Rosalie Ida ( née Blun ) 63 New York City Southampton New York City and maid , Miss Ellen Bird 31 New York City Southampton New York City 8 Sutton , Mr. Frederick 61 Haddonfield , New Jersey , US Southampton Haddonfield , New Jersey , US 46 Swift , Mrs. Margaret Welles ( née Barron ) 46 New York City Southampton New York City 8 Taussig , Mr. Emil 52 New York City Southampton New York City Taussig , Mrs. Tillie ( née Mandelbaum ) 39 New York City Southampton New York City 8 Taussig , Miss Ruth 18 New York City Southampton New York City 8 Taylor , Mr. Elmer Zebley 48 London , England , UK Southampton East Orange , New Jersey , US 5 Taylor , Mrs. Juliet Cummins ( née Wright ) 48 London , England , UK Southampton East Orange , New Jersey , US 5 Thayer , Mr. John Borland II 49 Haverford , Pennsylvania , US Cherbourg Haverford , Pennsylvania , US Thayer , Mrs. Marian Longsteth ( née Morris ) 39 Haverford , Pennsylvania , US Cherbourg Haverford , Pennsylvania , US and maid , Miss Margaret Fleming 42 Haverford , Pennsylvania , US Cherbourg Haverford , Pennsylvania , US Thayer , Mr. John Borland `` Jack '' III 17 Haverford , Pennsylvania , US Cherbourg Haverford , Pennsylvania , US Thorne , Mrs. Gertrude Maybelle ( née McMinn ) 37 New York City , New York , US Cherbourg New York City , New York , US Tucker , Mr. Gilbert Milligan Jr . 31 Albany , New York , US Cherbourg Albany , New York , US 7 Uruchurtu , Don Manuel E . 40 Mexico City , Mexico Cherbourg Mexico City , Mexico Van der Hoef , Mr. Wyckoff 61 Brooklyn , New York , US Belfast Brooklyn , New York , US 245 Walker , Mr. William Anderson 48 East Orange , New Jersey , US Southampton East Orange , New Jersey , US Warren , Mr. Frank Manley 63 Portland , Oregon , US Cherbourg Portland , Oregon , US Warren , Mrs. Anna Sophia ( née Atkinson ) 60 Portland , Oregon , US Cherbourg Portland , Oregon , US 5 Weir , Colonel John 59 New York City Southampton New York City White , Mr. Percival Wayland 54 Brunswick , Maine , US Southampton Brunswick , Maine , US White , Mr. Richard Frasar 21 Brunswick , Maine , US Southampton Brunswick , Maine , US 169 White , Mrs. Ella ( née Holmes ) 55 New York City Cherbourg New York City 8 and maid , Miss Amelia Mayo `` Nellie '' Bessette 39 New York City Cherbourg New York City 8 and manservant , Mr. Sante Righini 22 New York City Cherbourg New York City 232 Wick , Colonel George Dennick 58 Youngstown , Ohio , US Southampton Youngstown , Ohio , US Wick , Mrs. Mary ( née Hitchcock ) 45 Youngstown , Ohio , US Southampton Youngstown , Ohio , US 8 Wick , Miss Mary Natalie 31 Youngstown , Ohio , US Southampton Youngstown , Ohio , US 8 Widener , Mr. George Dunton 50 Philadelphia , Pennsylvania , US Southampton Philadelphia , Pennsylvania , US and valet , Mr. Edwin Herbert Keeping 33 Philadelphia , Pennsylvania , US Southampton Philadelphia , Pennsylvania , US 45 Widener , Mrs. Eleanor ( née Elkins ) 50 Philadelphia , Pennsylvania , US Southampton Philadelphia , Pennsylvania , US and maid , Miss Amalie Henriette `` Emily '' Gieger 35 Philadelphia , Pennsylvania , US Southampton Philadelphia , Pennsylvania , US Widener , Mr. Harry Elkins 27 Philadelphia , Pennsylvania , US Southampton Philadelphia , Pennsylvania , US Willard , Miss Constance 21 Duluth , Minnesota , US Southampton Duluth , Minnesota , US 8 Williams , Mr. Charles Duane 51 Geneva , Switzerland Cherbourg Radnor , Pennsylvania , US Williams , Mr. Richard Norris II 21 Geneva , Switzerland Cherbourg Radnor , Pennsylvania , US Woolner , Mr. Hugh 45 London , England , UK Southampton New York City Wright , Mr. George 62 Halifax , Nova Scotia , Canada Southampton Halifax , Nova Scotia , Canada Young , Miss Marie Grice 36 New York City Cherbourg New York City 8
  Fact 0.0: Allen, Miss Elizabeth Walton was 29 years old.
  Fact 0.1: Allen, Miss Elizabeth Walton is from St. Louis, Missouri, US.
  Fact 0.2: Allen, Miss Elizabeth Walton boarded at Southampton.
  Fact 0.3: Allen, Miss Elizabeth Walton's destination is St. Louis, Missouri, US.
  Fact 0.4: Allison, Mr. Hudson Joshua Creighton was 30 years old.
  Fact 0.5: Allison, Mr. Hudson Joshua Creighton is from Montreal, Quebec, Canada.
  Fact 0.6: Allison, Mr. Hudson Joshua Creighton boarded at Southampton.
  Fact 0.7: Allison, Mr. Hudson Joshua Creighton's destination is Montreal, Quebec, Canada.
  Fact 0.8: Allison, Mr. Hudson Joshua Creighton has 135 in the lifeboat or body column.
  Fact 0.9: Mr. George Swane was 19 years old.
  Fact 0.10: Mr. George Swane is listed as the chauffeur.
  Fact 0.11: Mr. George Swane is from Montreal, Quebec, Canada.
  Fact 0.12: Mr. George Swane boarded at Southampton.
  Fact 0.13: Mr. George Swane's destination is Montreal, Quebec, Canada.
  Fact 0.14: Mr. George Swane has 294 in the lifeboat or body column.
  Fact 0.15: Miss Amelia Mary "Mildred" Brown was 18 years old.
  Fact 0.16: Miss Amelia Mary "Mildred" Brown is listed as the cook.
  Fact 0.17: Miss Amelia Mary "Mildred" Brown is from London, England, UK.
  Fact 0.18: Miss Amelia Mary "Mildred" Brown boarded at Southampton.
  Fact 0.19: Miss Amelia Mary "Mildred" Brown's destination is Montreal, Quebec, Canada.
  Fact 0.20: Miss Amelia Mary "Mildred" Brown has 11 in the lifeboat or body column.
  Fact 0.21: Allison, Mrs. Bessie Waldo (née Daniels) was 25 years old.
  Fact 0.22: Allison, Mrs. Bessie Waldo (née Daniels) is from Montreal, Quebec, Canada.
  Fact 0.23: Allison, Mrs. Bessie Waldo (née Daniels) boarded at Southampton.
  Fact 0.24: Allison, Mrs. Bessie Waldo (née Daniels)'s destination is Montreal, Quebec, Canada.
  Fact 0.25: Miss Sarah Daniels was 33 years old.
  Fact 0.26: Miss Sarah Daniels is listed as the maid.
  Fact 0.27: Miss Sarah Daniels is from Montreal, Quebec, Canada.
  Fact 0.28: Miss Sarah Daniels boarded at Southampton.
  Fact 0.29: Miss Sarah Daniels's destination is Montreal, Quebec, Canada.
  Fact 0.30: Miss Sarah Daniels has 8 in the lifeboat or body column.
  Fact 0.31: Allison, Miss Helen Loraine is from Montreal, Quebec, Canada.
  Fact 0.32: Allison, Miss Helen Loraine boarded at Southampton.
  Fact 0.33: Allison, Miss Helen Loraine's destination is Montreal, Quebec, Canada.
  Fact 0.34: Allison, Master Hudson Trevor is listed as age 0.11 and as 11 months.
  Fact 0.35: Allison, Master Hudson Trevor is from Montreal, Quebec, Canada.
  Fact 0.36: Allison, Master Hudson Trevor boarded at Southampton.
  Fact 0.37: Allison, Master Hudson Trevor's destination is Montreal, Quebec, Canada.
  Fact 0.38: Allison, Master Hudson Trevor has 11 in the lifeboat or body column.
  Fact 0.39: Miss Alice Catherine Cleaver was 22 years old.
  Fact 0.40: Miss Alice Catherine Cleaver is listed as the nurse.
  Fact 0.41: Miss Alice Catherine Cleaver is from London, England, UK.
  Fact 0.42: Miss Alice Catherine Cleaver boarded at Southampton.
  Fact 0.43: Miss Alice Catherine Cleaver's destination is Montreal, Quebec, Canada.
  Fact 0.44: Miss Alice Catherine Cleaver has 11 in the lifeboat or body column.
  Fact 0.45: Anderson, Mr. Harry was 47 years old.
  Fact 0.46: Anderson, Mr. Harry is from New York City, New York, US.
  Fact 0.47: Anderson, Mr. Harry boarded at Southampton.
  Fact 0.48: Anderson, Mr. Harry's destination is New York City, New York, US.
  Fact 0.49: Andrews, Miss Kornelia Theodosia was 62 years old.
  Fact 0.50: Andrews, Miss Kornelia Theodosia is from Hudson, New York, US.
  Fact 0.51: Andrews, Miss Kornelia Theodosia boarded at Cherbourg.
  Fact 0.52: Andrews, Miss Kornelia Theodosia's destination is Hudson, New York, US.
  Fact 0.53: Andrews, Miss Kornelia Theodosia has 10 in the lifeboat or body column.
  Fact 0.54: Andrews, Mr. Thomas was 39 years old.
  Fact 0.55: Andrews, Mr. Thomas is from Belfast, Ireland, UK.
  Fact 0.56: Andrews, Mr. Thomas boarded at Belfast.
  Fact 0.57: Andrews, Mr. Thomas's destination is New York City.
  Fact 0.58: Appleton, Mrs. Charlotte Lane (née Lamson) was 53 years old.
  Fact 0.59: Appleton, Mrs. Charlotte Lane (née Lamson) is from New York City.
  Fact 0.60: Appleton, Mrs. Charlotte Lane (née Lamson) boarded at Southampton.
  Fact 0.61: Appleton, Mrs. Charlotte Lane (née Lamson)'s destination is New York City.
  Fact 0.62: Artagaveytia, Mr. Ramon was 71 years old.
  Fact 0.63: Artagaveytia, Mr. Ramon is from Buenos Aires, Argentina.
  Fact 0.64: Artagaveytia, Mr. Ramon boarded at Cherbourg.
  Fact 0.65: Artagaveytia, Mr. Ramon's destination is New York City.
  Fact 0.66: Artagaveytia, Mr. Ramon has 22 in the lifeboat or body column.
  Fact 0.67: Astor, Colonel John Jacob IV was 47 years old.
  Fact 0.68: Astor, Colonel John Jacob IV is from New York City.
  Fact 0.69: Astor, Colonel John Jacob IV boarded at Cherbourg.
  Fact 0.70: Astor, Colonel John Jacob IV's destination is New York City.
  Fact 0.71: Astor, Colonel John Jacob IV has 124 in the lifeboat or body column.
  Fact 0.72: Astor, Mrs. Madeleine Talmage (née Force) was 18 years old.
  Fact 0.73: Astor, Mrs. Madeleine Talmage (née Force) is from New York City.
  Fact 0.74: Astor, Mrs. Madeleine Talmage (née Force) boarded at Cherbourg.
  Fact 0.75: Astor, Mrs. Madeleine Talmage (née Force)'s destination is New York City.
  Fact 0.76: Miss Rosalie Bidois was 46 years old.
  Fact 0.77: Miss Rosalie Bidois is listed as the maid.
  Fact 0.78: Miss Rosalie Bidois is from New York City.
  Fact 0.79: Miss Rosalie Bidois boarded at Cherbourg.
  Fact 0.80: Miss Rosalie Bidois's destination is New York City.
  Fact 0.81: Miss Caroline Louise Endres was 39 years old.
  Fact 0.82: Miss Caroline Louise Endres is listed as the nurse.
  Fact 0.83: Miss Caroline Louise Endres is from New York City.
  Fact 0.84: Miss Caroline Louise Endres boarded at Cherbourg.
  Fact 0.85: Miss Caroline Louise Endres's destination is New York City.
  Fact 0.86: Aubart, Mrs. Léontine Pauline was 24 years old.
  Fact 0.87: Aubart, Mrs. Léontine Pauline is from Paris, France.
  Fact 0.88: Aubart, Mrs. Léontine Pauline boarded at Cherbourg.
  Fact 0.89: Aubart, Mrs. Léontine Pauline's destination is New York City.
  Fact 0.90: Aubart, Mrs. Léontine Pauline has 9 in the lifeboat or body column.
  Fact 0.91: Miss Emma Sägesser was 24 years old.
  Fact 0.92: Miss Emma Sägesser is listed as the maid.
  Fact 0.93: Miss Emma Sägesser is from Paris, France.
  Fact 0.94: Miss Emma Sägesser boarded at Cherbourg.
  Fact 0.95: Miss Emma Sägesser's destination is New York City.
  Fact 0.96: Miss Emma Sägesser has 9 in the lifeboat or body column.
  Fact 0.97: Barkworth, Mr. Algernon Henry Wilson was 47 years old.
  Fact 0.98: Barkworth, Mr. Algernon Henry Wilson is from Hessle, East Yorkshire, England, UK.
  Fact 0.99: Barkworth, Mr. Algernon Henry Wilson boarded at Southampton.
  Fact 0.100: Barkworth, Mr. Algernon Henry Wilson's destination is New York City.
  Fact 0.101: Baumann, Mr. John D. was 60 years old.
  Fact 0.102: Baumann, Mr. John D. is from New York City.
  Fact 0.103: Baumann, Mr. John D. boarded at Cherbourg.
  Fact 0.104: Baumann, Mr. John D.'s destination is New York City.
  Fact 0.105: Baxter, Mrs. Hélène (née de Lanaudière-Chaput) was 50 years old.
  Fact 0.106: Baxter, Mrs. Hélène (née de Lanaudière-Chaput) is from Montreal, Quebec, Canada.
  Fact 0.107: Baxter, Mrs. Hélène (née de Lanaudière-Chaput) boarded at Cherbourg.
  Fact 0.108: Baxter, Mrs. Hélène (née de Lanaudière-Chaput)'s destination is Montreal, Quebec, Canada.
  Fact 0.109: Baxter, Mrs. Hélène (née de Lanaudière-Chaput) has 6 in the lifeboat or body column.
  Fact 0.110: Baxter, Mr. Quigg Edmond was 24 years old.
  Fact 0.111: Baxter, Mr. Quigg Edmond is from Montreal, Quebec, Canada.
  Fact 0.112: Baxter, Mr. Quigg Edmond boarded at Cherbourg.
  Fact 0.113: Baxter, Mr. Quigg Edmond's destination is Montreal, Quebec, Canada.
  Fact 0.114: Beattie, Mr. Thomson was 36 years old.
  Fact 0.115: Beattie, Mr. Thomson is from Fergus, Ontario, Canada.
  Fact 0.116: Beattie, Mr. Thomson boarded at Southampton.
  Fact 0.117: Beattie, Mr. Thomson's destination is Fergus, Ontario, Canada.
  Fact 0.118: Beattie, Mr. Thomson has 331 in the lifeboat or body column.
  Fact 0.119: Beckwith, Mr. Richard Leonard was 37 years old.
  Fact 0.120: Beckwith, Mr. Richard Leonard is from New York City.
  Fact 0.121: Beckwith, Mr. Richard Leonard boarded at Southampton.
  Fact 0.122: Beckwith, Mr. Richard Leonard's destination is New York City.
  Fact 0.123: Beckwith, Mr. Richard Leonard has 5 in the lifeboat or body column.
  Fact 0.124: Beckwith, Mrs. Sallie (née Monypeny) was 46 years old.
  Fact 0.125: Beckwith, Mrs. Sallie (née Monypeny) is from New York City.
  Fact 0.126: Beckwith, Mrs. Sallie (née Monypeny) boarded at Southampton.
  Fact 0.127: Beckwith, Mrs. Sallie (née Monypeny)'s destination is New York City.
  Fact 0.128: Beckwith, Mrs. Sallie (née Monypeny) has 5 in the lifeboat or body column.
  Fact 0.129: Behr, Mr. Karl Howell was 26 years old.
  Fact 0.130: Behr, Mr. Karl Howell is from New York City.
  Fact 0.131: Behr, Mr. Karl Howell boarded at Cherbourg.
  Fact 0.132: Behr, Mr. Karl Howell's destination is New York City.
  Fact 0.133: Behr, Mr. Karl Howell has 5 in the lifeboat or body column.
  Fact 0.134: Birnbaum, Mr. Jakob was 24 years old.
  Fact 0.135: Birnbaum, Mr. Jakob is from Antwerp, Belgium.
  Fact 0.136: Birnbaum, Mr. Jakob boarded at Cherbourg.
  Fact 0.137: Birnbaum, Mr. Jakob's destination is San Francisco, California, US.
  Fact 0.138: Birnbaum, Mr. Jakob has 148 in the lifeboat or body column.
  Fact 0.139: Bishop, Mr. Dickinson H. "Dick" was 25 years old.
  Fact 0.140: Bishop, Mr. Dickinson H. "Dick" is from Dowagiac, Michigan, US.
  Fact 0.141: Bishop, Mr. Dickinson H. "Dick" boarded at Cherbourg.
  Fact 0.142: Bishop, Mr. Dickinson H. "Dick"'s destination is Dowagiac, Michigan, US.
  Fact 0.143: Bishop, Mr. Dickinson H. "Dick" has 7 in the lifeboat or body column.
  Fact 0.144: Bishop, Mrs. Helen (née Walton) was 19 years old.
  Fact 0.145: Bishop, Mrs. Helen (née Walton) is from Dowagiac, Michigan, US.
  Fact 0.146: Bishop, Mrs. Helen (née Walton) boarded at Cherbourg.
  Fact 0.147: Bishop, Mrs. Helen (née Walton)'s destination is Dowagiac, Michigan, US.
  Fact 0.148: Bishop, Mrs. Helen (née Walton) has 7 in the lifeboat or body column.
  Fact 0.149: Björnström-Steffanson, Mr. Mauritz Håkan was 28 years old.
  Fact 0.150: Björnström-Steffanson, Mr. Mauritz Håkan is from Stockholm, Sweden.
  Fact 0.151: Björnström-Steffanson, Mr. Mauritz Håkan boarded at Southampton.
  Fact 0.152: Björnström-Steffanson, Mr. Mauritz Håkan's destination is Washington, D.C., US.
  Fact 0.153: Blackwell, Mr. Stephen Weart was 45 years old.
  Fact 0.154: Blackwell, Mr. Stephen Weart is from Trenton, New Jersey, US.
  Fact 0.155: Blackwell, Mr. Stephen Weart boarded at Southampton.
  Fact 0.156: Blackwell, Mr. Stephen Weart's destination is Trenton, New Jersey, US.
  Fact 0.157: Blank, Mr. Henry was 39 years old.
  Fact 0.158: Blank, Mr. Henry is from Glen Ridge, New Jersey, US.
  Fact 0.159: Blank, Mr. Henry boarded at Cherbourg.
  Fact 0.160: Blank, Mr. Henry's destination is Glen Ridge, New Jersey, US.
  Fact 0.161: Blank, Mr. Henry has 7 in the lifeboat or body column.
  Fact 0.162: Bonnell, Miss Elizabeth was 61 years old.
  Fact 0.163: Bonnell, Miss Elizabeth is from Youngstown, Ohio, US.
  Fact 0.164: Bonnell, Miss Elizabeth boarded at Southampton.
  Fact 0.165: Bonnell, Miss Elizabeth's destination is Youngstown, Ohio, US.
  Fact 0.166: Bonnell, Miss Elizabeth has 8 in the lifeboat or body column.
  Fact 0.167: Bonnell, Miss Caroline was 30 years old.
  Fact 0.168: Bonnell, Miss Caroline is from Youngstown, Ohio, US.
  Fact 0.169: Bonnell, Miss Caroline boarded at Southampton.
  Fact 0.170: Bonnell, Miss Caroline's destination is Youngstown, Ohio, US.
  Fact 0.171: Bonnell, Miss Caroline has 8 in the lifeboat or body column.
  Fact 0.172: Borebank, Mr. John James was 42 years old.
  Fact 0.173: Borebank, Mr. John James is from London, England, UK.
  Fact 0.174: Borebank, Mr. John James boarded at Southampton.
  Fact 0.175: Borebank, Mr. John James's destination is Toronto, Ontario, Canada.
  Fact 0.176: Bowerman, Miss Elsie Edith was 22 years old.
  Fact 0.177: Bowerman, Miss Elsie Edith is from St. Leonards-on-Sea, East Sussex, England, UK.
  Fact 0.178: Bowerman, Miss Elsie Edith boarded at Southampton.
  Fact 0.179: Bowerman, Miss Elsie Edith's destination is New York City.
  Fact 0.180: Bowerman, Miss Elsie Edith has 6 in the lifeboat or body column.
  Fact 0.181: Brady, Mr. John Bertram was 41 years old.
  Fact 0.182: Brady, Mr. John Bertram is from Pomeroy, Washington, US.
  Fact 0.183: Brady, Mr. John Bertram boarded at Southampton.
  Fact 0.184: Brady, Mr. John Bertram's destination is Pomeroy, Washington, US.
  Fact 0.185: Brandeis, Mr. Emil was 48 years old.
  Fact 0.186: Brandeis, Mr. Emil is from Omaha, Nebraska, US.
  Fact 0.187: Brandeis, Mr. Emil boarded at Cherbourg.
  Fact 0.188: Brandeis, Mr. Emil's destination is Omaha, Nebraska, US.
  Fact 0.189: Brandeis, Mr. Emil has 208 in the lifeboat or body column.
  Fact 0.190: Brereton, Mr. George Andrew (alias George A. Brayton) was 37 years old.
  Fact 0.191: Brereton, Mr. George Andrew (alias George A. Brayton) is from Los Angeles, US.
  Fact 0.192: Brereton, Mr. George Andrew (alias George A. Brayton) boarded at Southampton.
  Fact 0.193: Brereton, Mr. George Andrew (alias George A. Brayton)'s destination is Los Angeles, California, US.
  Fact 0.194: Brereton, Mr. George Andrew (alias George A. Brayton) has 9 in the lifeboat or body column.
  Fact 0.195: Brewe, Dr. Arthur Jackson was 45 years old.
  Fact 0.196: Brewe, Dr. Arthur Jackson is from Philadelphia, Pennsylvania, US.
  Fact 0.197: Brewe, Dr. Arthur Jackson boarded at Cherbourg.
  Fact 0.198: Brewe, Dr. Arthur Jackson's destination is Philadelphia, Pennsylvania, US.
  Fact 0.199: Brown, Mrs. Caroline Lane (née Lamson) was 59 years old.
  Fact 0.200: Brown, Mrs. Caroline Lane (née Lamson) is from Belmont, Massachusetts, US.
  Fact 0.201: Brown, Mrs. Caroline Lane (née Lamson) boarded at Southampton.
  Fact 0.202: Brown, Mrs. Caroline Lane (née Lamson)'s destination is Belmont, Massachusetts, US.
  Fact 0.203: Brown, Mrs. Margaret (née Tobin) was 44 years old.
  Fact 0.204: Brown, Mrs. Margaret (née Tobin) is from Denver, Colorado, US.
  Fact 0.205: Brown, Mrs. Margaret (née Tobin) boarded at Cherbourg.
  Fact 0.206: Brown, Mrs. Margaret (née Tobin)'s destination is Denver, Colorado, US.
  Fact 0.207: Brown, Mrs. Margaret (née Tobin) has 6 in the lifeboat or body column.
  Fact 0.208: Bucknell, Mrs. Emma Eliza (née Ward) was 59 years old.
  Fact 0.209: Bucknell, Mrs. Emma Eliza (née Ward) is from Philadelphia, Pennsylvania, US.
  Fact 0.210: Bucknell, Mrs. Emma Eliza (née Ward) boarded at Cherbourg.
  Fact 0.211: Bucknell, Mrs. Emma Eliza (née Ward)'s destination is Philadelphia, Pennsylvania, US.
  Fact 0.212: Bucknell, Mrs. Emma Eliza (née Ward) has 8 in the lifeboat or body column.
  Fact 0.213: Miss Albina Bazzani was 36 years old.
  Fact 0.214: Miss Albina Bazzani is listed as the maid.
  Fact 0.215: Miss Albina Bazzani is from Philadelphia, Pennsylvania, US.
  Fact 0.216: Miss Albina Bazzani boarded at Cherbourg.
  Fact 0.217: Miss Albina Bazzani's destination is Philadelphia, Pennsylvania, US.
  Fact 0.218: Miss Albina Bazzani has 8 in the lifeboat or body column.
  Fact 0.219: Butt, Major Archibald Willingham was 46 years old.
  Fact 0.220: Butt, Major Archibald Willingham is from Washington, D.C., US.
  Fact 0.221: Butt, Major Archibald Willingham boarded at Southampton.
  Fact 0.222: Butt, Major Archibald Willingham's destination is Washington, D.C., US.
  Fact 0.223: Calderhead, Mr. Edward Pennington was 42 years old.
  Fact 0.224: Calderhead, Mr. Edward Pennington is from New York City.
  Fact 0.225: Calderhead, Mr. Edward Pennington boarded at Southampton.
  Fact 0.226: Calderhead, Mr. Edward Pennington's destination is New York City.
  Fact 0.227: Calderhead, Mr. Edward Pennington has 5 in the lifeboat or body column.
  Fact 0.228: Candee, Mrs. Helen Churchill (née Hungerford) was 53 years old.
  Fact 0.229: Candee, Mrs. Helen Churchill (née Hungerford) is from Washington, D.C., US.
  Fact 0.230: Candee, Mrs. Helen Churchill (née Hungerford) boarded at Cherbourg.
  Fact 0.231: Candee, Mrs. Helen Churchill (née Hungerford)'s destination is Washington, D.C., US.
  Fact 0.232: Candee, Mrs. Helen Churchill (née Hungerford) has 6 in the lifeboat or body column.
  Fact 0.233: Cardeza, Mrs. Charlotte Wardle (née Drake) was 58 years old.
  Fact 0.234: Cardeza, Mrs. Charlotte Wardle (née Drake) is from Germantown, Pennsylvania, US.
  Fact 0.235: Cardeza, Mrs. Charlotte Wardle (née Drake) boarded at Cherbourg.
  Fact 0.236: Cardeza, Mrs. Charlotte Wardle (née Drake)'s destination is Germantown, Pennsylvania, US.
  Fact 0.237: Miss Annie Moore Ward was 38 years old.
  Fact 0.238: Miss Annie Moore Ward is listed as the maid.
  Fact 0.239: Miss Annie Moore Ward is from Germantown, Pennsylvania, US.
  Fact 0.240: Miss Annie Moore Ward boarded at Cherbourg.
  Fact 0.241: Miss Annie Moore Ward's destination is Germantown, Pennsylvania, US.
  Fact 0.242: Cardeza, Mr. Thomas Drake Martinez was 36 years old.
  Fact 0.243: Cardeza, Mr. Thomas Drake Martinez is from Germantown, Pennsylvania, US.
  Fact 0.244: Cardeza, Mr. Thomas Drake Martinez boarded at Cherbourg.
  Fact 0.245: Cardeza, Mr. Thomas Drake Martinez's destination is Germantown, Pennsylvania, US.
  Fact 0.246: Mr. Gustave J. Lesueur was 35 years old.
  Fact 0.247: Mr. Gustave J. Lesueur is listed as the valet.
  Fact 0.248: Mr. Gustave J. Lesueur is from Germantown, Pennsylvania, US.
  Fact 0.249: Mr. Gustave J. Lesueur boarded at Cherbourg.
  Fact 0.250: Mr. Gustave J. Lesueur's destination is Germantown, Pennsylvania, US.
  Fact 0.251: Carlsson, Mr. Frans Olof was 33 years old.
  Fact 0.252: Carlsson, Mr. Frans Olof is from New York City.
  Fact 0.253: Carlsson, Mr. Frans Olof boarded at Southampton.
  Fact 0.254: Carlsson, Mr. Frans Olof's destination is New York City.
  Fact 0.255: Carrau, Mr. Francisco M. was 31 years old.
  Fact 0.256: Carrau, Mr. Francisco M. is from Montevideo, Uruguay.
  Fact 0.257: Carrau, Mr. Francisco M. boarded at Southampton.
  Fact 0.258: Carrau, Mr. Francisco M.'s destination is Montevideo, Uruguay.
  Fact 0.259: Carrau, Mr. José Pedro was 17 years old.
  Fact 0.260: Carrau, Mr. José Pedro is from Montevideo, Uruguay.
  Fact 0.261: Carrau, Mr. José Pedro boarded at Southampton.
  Fact 0.262: Carrau, Mr. José Pedro's destination is Montevideo, Uruguay.
  Fact 0.263: Carter, Mr. William Ernest was 36 years old.
  Fact 0.264: Carter, Mr. William Ernest is from Bryn Mawr, Pennsylvania, US.
  Fact 0.265: Carter, Mr. William Ernest boarded at Southampton.
  Fact 0.266: Carter, Mr. William Ernest's destination is Bryn Mawr, Pennsylvania, US.
  Fact 0.267: Mr. Alexander Cairns was 28 years old.
  Fact 0.268: Mr. Alexander Cairns is listed as the valet.
  Fact 0.269: Mr. Alexander Cairns is from Bryn Mawr, Pennsylvania, US.
  Fact 0.270: Mr. Alexander Cairns boarded at Southampton.
  Fact 0.271: Mr. Alexander Cairns's destination is Bryn Mawr, Pennsylvania, US.
  Fact 0.272: Mr. Charles Augustus Aldworth was 30 years old.
  Fact 0.273: Mr. Charles Augustus Aldworth is listed as the chauffeur.
  Fact 0.274: Mr. Charles Augustus Aldworth is from Bryn Mawr, Pennsylvania, US.
  Fact 0.275: Mr. Charles Augustus Aldworth boarded at Southampton.
  Fact 0.276: Mr. Charles Augustus Aldworth's destination is Bryn Mawr, Pennsylvania, US.
  Fact 0.277: Carter, Mrs. Lucile (née Polk) was 36 years old.
  Fact 0.278: Carter, Mrs. Lucile (née Polk) is from Bryn Mawr, Pennsylvania, US.
  Fact 0.279: Carter, Mrs. Lucile (née Polk) boarded at Southampton.
  Fact 0.280: Carter, Mrs. Lucile (née Polk)'s destination is Bryn Mawr, Pennsylvania, US.
  Fact 0.281: Miss Auguste Serreplan was 30 years old.
  Fact 0.282: Miss Auguste Serreplan is listed as the maid.
  Fact 0.283: Miss Auguste Serreplan is from Bryn Mawr, Pennsylvania, US.
  Fact 0.284: Miss Auguste Serreplan boarded at Southampton.
  Fact 0.285: Miss Auguste Serreplan's destination is Bryn Mawr, Pennsylvania, US.
  Fact 0.286: Carter, Miss Lucile Polk was 13 years old.
  Fact 0.287: Carter, Miss Lucile Polk is from Bryn Mawr, Pennsylvania, US.
  Fact 0.288: Carter, Miss Lucile Polk boarded at Southampton.
  Fact 0.289: Carter, Miss Lucile Polk's destination is Bryn Mawr, Pennsylvania, US.
  Fact 0.290: Carter, Master William Thornton II was 11 years old.
  Fact 0.291: Carter, Master William Thornton II is from Bryn Mawr, Pennsylvania, US.
  Fact 0.292: Carter, Master William Thornton II boarded at Southampton.
  Fact 0.293: Carter, Master William Thornton II's destination is Bryn Mawr, Pennsylvania, US.
  Fact 0.294: Case, Mr. Howard Brown was 49 years old.
  Fact 0.295: Case, Mr. Howard Brown is from Ascot, Berkshire, England, UK.
  Fact 0.296: Case, Mr. Howard Brown boarded at Southampton.
  Fact 0.297: Case, Mr. Howard Brown's destination is Rochester, New York, US.
  Fact 0.298: Cassebeer, Mrs. Eleanor Genevieve (née Fosdick) was 36 years old.
  Fact 0.299: Cassebeer, Mrs. Eleanor Genevieve (née Fosdick) is from New York City.
  Fact 0.300: Cassebeer, Mrs. Eleanor Genevieve (née Fosdick) boarded at Cherbourg.
  Fact 0.301: Cassebeer, Mrs. Eleanor Genevieve (née Fosdick)'s destination is New York City.
  Fact 0.302: Cassebeer, Mrs. Eleanor Genevieve (née Fosdick) has 5 in the lifeboat or body column.
  Fact 0.303: Cavendish, Mr. Tyrell William was 36 years old.
  Fact 0.304: Cavendish, Mr. Tyrell William is from London, England, UK.
  Fact 0.305: Cavendish, Mr. Tyrell William boarded at Southampton.
  Fact 0.306: Cavendish, Mr. Tyrell William's destination is New York City.
  Fact 0.307: Cavendish, Mr. Tyrell William has 172 in the lifeboat or body column.
  Fact 0.308: Cavendish, Mrs. Julia Florence (née Siegel) was 25 years old.
  Fact 0.309: Cavendish, Mrs. Julia Florence (née Siegel) is from London, England, UK.
  Fact 0.310: Cavendish, Mrs. Julia Florence (née Siegel) boarded at Southampton.
  Fact 0.311: Cavendish, Mrs. Julia Florence (née Siegel)'s destination is New York City.
  Fact 0.312: Cavendish, Mrs. Julia Florence (née Siegel) has 6 in the lifeboat or body column.
  Fact 0.313: Miss Ellen "Nellie" Barber was 26 years old.
  Fact 0.314: Miss Ellen "Nellie" Barber is listed as the maid.
  Fact 0.315: Miss Ellen "Nellie" Barber is from London, England, UK.
  Fact 0.316: Miss Ellen "Nellie" Barber boarded at Southampton.
  Fact 0.317: Miss Ellen "Nellie" Barber's destination is New York City.
  Fact 0.318: Miss Ellen "Nellie" Barber has 6 in the lifeboat or body column.
  Fact 0.319: Chaffee, Mr. Hubert Fuller was 46 years old.
  Fact 0.320: Chaffee, Mr. Hubert Fuller is from Amenia, North Dakota, US.
  Fact 0.321: Chaffee, Mr. Hubert Fuller boarded at Southampton.
  Fact 0.322: Chaffee, Mr. Hubert Fuller's destination is Amenia, North Dakota, US.
  Fact 0.323: Chaffee, Mrs. Carrie Constance (née Toogood) was 47 years old.
  Fact 0.324: Chaffee, Mrs. Carrie Constance (née Toogood) is from Amenia, North Dakota, US.
  Fact 0.325: Chaffee, Mrs. Carrie Constance (née Toogood) boarded at Southampton.
  Fact 0.326: Chaffee, Mrs. Carrie Constance (née Toogood)'s destination is Amenia, North Dakota, US.
  Fact 0.327: Chambers, Mr. Norman Campbell was 27 years old.
  Fact 0.328: Chambers, Mr. Norman Campbell is from New York City.
  Fact 0.329: Chambers, Mr. Norman Campbell boarded at Southampton.
  Fact 0.330: Chambers, Mr. Norman Campbell's destination is New York City.
  Fact 0.331: Chambers, Mr. Norman Campbell has 5 in the lifeboat or body column.
  Fact 0.332: Chambers, Mrs. Bertha (née Griggs) was 32 years old.
  Fact 0.333: Chambers, Mrs. Bertha (née Griggs) is from New York City.
  Fact 0.334: Chambers, Mrs. Bertha (née Griggs) boarded at Southampton.
  Fact 0.335: Chambers, Mrs. Bertha (née Griggs)'s destination is New York City.
  Fact 0.336: Chambers, Mrs. Bertha (née Griggs) has 5 in the lifeboat or body column.
  Fact 0.337: Cherry, Miss Gladys was 30 years old.
  Fact 0.338: Cherry, Miss Gladys is from London, England, UK.
  Fact 0.339: Cherry, Miss Gladys boarded at Southampton.
  Fact 0.340: Cherry, Miss Gladys's destination is Vancouver, British Columbia, Canada.
  Fact 0.341: Cherry, Miss Gladys has 8 in the lifeboat or body column.
  Fact 0.342: Chevré, Mr. Paul Romaine Marie Léonce was 45 years old.
  Fact 0.343: Chevré, Mr. Paul Romaine Marie Léonce is from Paris, France.
  Fact 0.344: Chevré, Mr. Paul Romaine Marie Léonce boarded at Cherbourg.
  Fact 0.345: Chevré, Mr. Paul Romaine Marie Léonce's destination is Ottawa, Ontario, Canada.
  Fact 0.346: Chevré, Mr. Paul Romaine Marie Léonce has 7 in the lifeboat or body column.
  Fact 0.347: Chibnall, Mrs. Edith Martha Bowerman (née Barber) was 48 years old.
  Fact 0.348: Chibnall, Mrs. Edith Martha Bowerman (née Barber) is from St. Leonards-on-Sea, East Sussex, England, UK.
  Fact 0.349: Chibnall, Mrs. Edith Martha Bowerman (née Barber) boarded at Southampton.
  Fact 0.350: Chibnall, Mrs. Edith Martha Bowerman (née Barber)'s destination is New York City.
  Fact 0.351: Chibnall, Mrs. Edith Martha Bowerman (née Barber) has 6 in the lifeboat or body column.
  Fact 0.352: Chisholm, Mr. Roderick Robert Crispin was 40 years old.
  Fact 0.353: Chisholm, Mr. Roderick Robert Crispin is from Belfast, Ireland, UK.
  Fact 0.354: Chisholm, Mr. Roderick Robert Crispin boarded at Belfast.
  Fact 0.355: Chisholm, Mr. Roderick Robert Crispin's destination is New York City.
  Fact 0.356: Clark, Mr. Walter Miller was 27 years old.
  Fact 0.357: Clark, Mr. Walter Miller is from Los Angeles, California, US.
  Fact 0.358: Clark, Mr. Walter Miller boarded at Cherbourg.
  Fact 0.359: Clark, Mr. Walter Miller's destination is Los Angeles, California, US.
  Fact 0.360: Clark, Mrs. Virginia Estelle (née McDowell) was 26 years old.
  Fact 0.361: Clark, Mrs. Virginia Estelle (née McDowell) is from Los Angeles, California, US.
  Fact 0.362: Clark, Mrs. Virginia Estelle (née McDowell) boarded at Cherbourg.
  Fact 0.363: Clark, Mrs. Virginia Estelle (née McDowell)'s destination is Los Angeles, California, US.
  Fact 0.364: Clifford, Mr. George Quincy was 40 years old.
  Fact 0.365: Clifford, Mr. George Quincy is from Stoughton, Massachusetts, US.
  Fact 0.366: Clifford, Mr. George Quincy boarded at Southampton.
  Fact 0.367: Clifford, Mr. George Quincy's destination is Stoughton, Massachusetts.
  Fact 0.368: Colley, Mr. Edward Pomeroy was 37 years old.
  Fact 0.369: Colley, Mr. Edward Pomeroy is from Dublin, Ireland, UK.
  Fact 0.370: Colley, Mr. Edward Pomeroy boarded at Southampton.
  Fact 0.371: Colley, Mr. Edward Pomeroy's destination is Vancouver, British Columbia, Canada.
  Fact 0.372: Compton, Mrs. Mary Eliza (née Ingersoll) was 64 years old.
  Fact 0.373: Compton, Mrs. Mary Eliza (née Ingersoll) is from Lakewood, New Jersey, US.
  Fact 0.374: Compton, Mrs. Mary Eliza (née Ingersoll) boarded at Cherbourg.
  Fact 0.375: Compton, Mrs. Mary Eliza (née Ingersoll)'s destination is Lakewood, New Jersey, US.
  Fact 0.376: Compton, Mrs. Mary Eliza (née Ingersoll) has 14 in the lifeboat or body column.
  Fact 0.377: Compton, Miss Sara Rebecca was 39 years old.
  Fact 0.378: Compton, Miss Sara Rebecca is from Lakewood, New Jersey, US.
  Fact 0.379: Compton, Miss Sara Rebecca boarded at Cherbourg.
  Fact 0.380: Compton, Miss Sara Rebecca's destination is Lakewood, New Jersey, US.
  Fact 0.381: Compton, Miss Sara Rebecca has 14 in the lifeboat or body column.
  Fact 0.382: Compton, Mr. Alexander Taylor Jr. was 37 years old.
  Fact 0.383: Compton, Mr. Alexander Taylor Jr. is from Lakewood, New Jersey, US.
  Fact 0.384: Compton, Mr. Alexander Taylor Jr. boarded at Cherbourg.
  Fact 0.385: Compton, Mr. Alexander Taylor Jr.'s destination is Lakewood, New Jersey, US.
  Fact 0.386: Cornell, Mrs. Malvina Helen (née Lamson) was 55 years old.
  Fact 0.387: Cornell, Mrs. Malvina Helen (née Lamson) is from New York City.
  Fact 0.388: Cornell, Mrs. Malvina Helen (née Lamson) boarded at Southampton.
  Fact 0.389: Cornell, Mrs. Malvina Helen (née Lamson)'s destination is New York City.
  Fact 0.390: Crafton, Mr. John Bertram was 59 years old.
  Fact 0.391: Crafton, Mr. John Bertram is from Roachdale, Indiana, US.
  Fact 0.392: Crafton, Mr. John Bertram boarded at Southampton.
  Fact 0.393: Crafton, Mr. John Bertram's destination is Roachdale, Indiana, US.
  Fact 0.394: Crosby, Captain Edward was 70 years old.
  Fact 0.395: Crosby, Captain Edward is from Milwaukee, Wisconsin, US.
  Fact 0.396: Crosby, Captain Edward boarded at Southampton.
  Fact 0.397: Crosby, Captain Edward's destination is Milwaukee, Wisconsin, US.
  Fact 0.398: Crosby, Captain Edward has 269 in the lifeboat or body column.
  Fact 0.399: Crosby, Mrs. Catherine Elizabeth (née Halstead) was 64 years old.
  Fact 0.400: Crosby, Mrs. Catherine Elizabeth (née Halstead) is from Milwaukee, Wisconsin, US.
  Fact 0.401: Crosby, Mrs. Catherine Elizabeth (née Halstead) boarded at Southampton.
  Fact 0.402: Crosby, Mrs. Catherine Elizabeth (née Halstead)'s destination is Milwaukee, Wisconsin, US.
  Fact 0.403: Crosby, Mrs. Catherine Elizabeth (née Halstead) has 7 in the lifeboat or body column.
  Fact 0.404: Crosby, Miss Harriette Rebecca was 39 years old.
  Fact 0.405: Crosby, Miss Harriette Rebecca is from Milwaukee, Wisconsin, US.
  Fact 0.406: Crosby, Miss Harriette Rebecca boarded at Southampton.
  Fact 0.407: Crosby, Miss Harriette Rebecca's destination is Milwaukee, Wisconsin, US.
  Fact 0.408: Crosby, Miss Harriette Rebecca has 7 in the lifeboat or body column.
  Fact 0.409: Cumings, Mr. John Bradley was 39 years old.
  Fact 0.410: Cumings, Mr. John Bradley is from New York City.
  Fact 0.411: Cumings, Mr. John Bradley boarded at Cherbourg.
  Fact 0.412: Cumings, Mr. John Bradley's destination is New York City.
  Fact 0.413: Cumings, Mrs. Florence Briggs (née Thayer) was 35 years old.
  Fact 0.414: Cumings, Mrs. Florence Briggs (née Thayer) is from New York City.
  Fact 0.415: Cumings, Mrs. Florence Briggs (née Thayer) boarded at Cherbourg.
  Fact 0.416: Cumings, Mrs. Florence Briggs (née Thayer)'s destination is New York, US.
  Fact 0.417: Daly, Mr. Peter Dennis was 51 years old.
  Fact 0.418: Daly, Mr. Peter Dennis is from Lima, Peru.
  Fact 0.419: Daly, Mr. Peter Dennis boarded at Southampton.
  Fact 0.420: Daly, Mr. Peter Dennis's destination is Lima, Peru.
  Fact 0.421: Daniel, Mr. Robert Williams was 27 years old.
  Fact 0.422: Daniel, Mr. Robert Williams is from Philadelphia, Pennsylvania, US.
  Fact 0.423: Daniel, Mr. Robert Williams boarded at Southampton.
  Fact 0.424: Daniel, Mr. Robert Williams's destination is Philadelphia, Pennsylvania, US.
  Fact 0.425: Davidson, Mr. Thornton was 31 years old.
  Fact 0.426: Davidson, Mr. Thornton is from Montreal, Quebec, Canada.
  Fact 0.427: Davidson, Mr. Thornton boarded at Southampton.
  Fact 0.428: Davidson, Mr. Thornton's destination is Montreal, Quebec, Canada.
  Fact 0.429: Davidson, Mrs. Orian (née Hays) was 27 years old.
  Fact 0.430: Davidson, Mrs. Orian (née Hays) is from Montreal, Quebec, Canada.
  Fact 0.431: Davidson, Mrs. Orian (née Hays) boarded at Southampton.
  Fact 0.432: Davidson, Mrs. Orian (née Hays)'s destination is Montreal, Quebec, Canada.
  Fact 0.433: Dick, Mr. Albert Adrian was 31 years old.
  Fact 0.434: Dick, Mr. Albert Adrian is from Calgary, Alberta, Canada.
  Fact 0.435: Dick, Mr. Albert Adrian boarded at Southampton.
  Fact 0.436: Dick, Mr. Albert Adrian's destination is Calgary, Alberta, Canada.
  Fact 0.437: Dick, Mrs. Vera (née Gillespie) was 17 years old.
  Fact 0.438: Dick, Mrs. Vera (née Gillespie) is from Calgary, Alberta, Canada.
  Fact 0.439: Dick, Mrs. Vera (née Gillespie) boarded at Southampton.
  Fact 0.440: Dick, Mrs. Vera (née Gillespie)'s destination is Calgary, Alberta, Canada.
  Fact 0.441: Dineston, Mrs. Nancy May Bowles was 28 years old.
  Fact 0.442: Dineston, Mrs. Nancy May Bowles is from London, England, UK.
  Fact 0.443: Dineston, Mrs. Nancy May Bowles boarded at Southampton.
  Fact 0.444: Dineston, Mrs. Nancy May Bowles's destination is New York City, USA.
  Fact 0.445: Dineston, George Samuel was 30 years old.
  Fact 0.446: Dineston, George Samuel is from London, England, UK.
  Fact 0.447: Dineston, George Samuel boarded at Southampton.
  Fact 0.448: Dineston, George Samuel's destination is New York City, USA.
  Fact 0.449: Dodge, Dr. Washington was 52 years old.
  Fact 0.450: Dodge, Dr. Washington is from San Francisco, California, US.
  Fact 0.451: Dodge, Dr. Washington boarded at Southampton.
  Fact 0.452: Dodge, Dr. Washington's destination is San Francisco, California, US.
  Fact 0.453: Dodge, Dr. Washington has 13 in the lifeboat or body column.
  Fact 0.454: Dodge, Mrs. Ruth (née Vidaver) was 34 years old.
  Fact 0.455: Dodge, Mrs. Ruth (née Vidaver) is from San Francisco, California, US.
  Fact 0.456: Dodge, Mrs. Ruth (née Vidaver) boarded at Southampton.
  Fact 0.457: Dodge, Mrs. Ruth (née Vidaver)'s destination is San Francisco, California, US.
  Fact 0.458: Dodge, Mrs. Ruth (née Vidaver) has 5 in the lifeboat or body column.
  Fact 0.459: Dodge, Master Washington, Jr. is from San Francisco, California, US.
  Fact 0.460: Dodge, Master Washington, Jr. boarded at Southampton.
  Fact 0.461: Dodge, Master Washington, Jr.'s destination is San Francisco, California, US.
  Fact 0.462: Dodge, Master Washington, Jr. has 5 in the lifeboat or body column.
  Fact 0.463: Douglas, Mr. Walter Donald was 50 years old.
  Fact 0.464: Douglas, Mr. Walter Donald is from Minneapolis, Minnesota, US.
  Fact 0.465: Douglas, Mr. Walter Donald boarded at Cherbourg.
  Fact 0.466: Douglas, Mr. Walter Donald's destination is Minneapolis, Minnesota, US.
  Fact 0.467: Douglas, Mr. Walter Donald has 62 in the lifeboat or body column.
  Fact 0.468: Douglas, Mrs. Mahala (née Dutton) was 48 years old.
  Fact 0.469: Douglas, Mrs. Mahala (née Dutton) is from Minneapolis, Minnesota, US.
  Fact 0.470: Douglas, Mrs. Mahala (née Dutton) boarded at Cherbourg.
  Fact 0.471: Douglas, Mrs. Mahala (née Dutton)'s destination is Minneapolis, Minnesota, US.
  Fact 0.472: Miss Berthe Leroy was 27 years old.
  Fact 0.473: Miss Berthe Leroy is listed as the maid.
  Fact 0.474: Miss Berthe Leroy is from Minneapolis, Minnesota, US.
  Fact 0.475: Miss Berthe Leroy boarded at Cherbourg.
  Fact 0.476: Miss Berthe Leroy's destination is Minneapolis, Minnesota, US.
  Fact 0.477: Douglas, Mrs. Mary Hélène (née Baxter) was 27 years old.
  Fact 0.478: Douglas, Mrs. Mary Hélène (née Baxter) is from Montreal, Quebec, Canada.
  Fact 0.479: Douglas, Mrs. Mary Hélène (née Baxter) boarded at Cherbourg.
  Fact 0.480: Douglas, Mrs. Mary Hélène (née Baxter)'s destination is Montreal, Quebec, Canada.
  Fact 0.481: Douglas, Mrs. Mary Hélène (née Baxter) has 6 in the lifeboat or body column.
  Fact 0.482: Duff Gordon, Sir Cosmo Edmund was 49 years old.
  Fact 0.483: Duff Gordon, Sir Cosmo Edmund is from London, England, UK.
  Fact 0.484: Duff Gordon, Sir Cosmo Edmund boarded at Cherbourg.
  Fact 0.485: Duff Gordon, Sir Cosmo Edmund's destination is New York City.
  Fact 0.486: Duff Gordon, Lucy Christiana, Lady (née Sutherland) was 48 years old.
  Fact 0.487: Duff Gordon, Lucy Christiana, Lady (née Sutherland) is from London, England, UK.
  Fact 0.488: Duff Gordon, Lucy Christiana, Lady (née Sutherland) boarded at Cherbourg.
  Fact 0.489: Duff Gordon, Lucy Christiana, Lady (née Sutherland)'s destination is New York City.
  Fact 0.490: Miss Laura Mabel Francatelli was 31 years old.
  Fact 0.491: Miss Laura Mabel Francatelli is listed as the secretary.
  Fact 0.492: Miss Laura Mabel Francatelli is from London, England, UK.
  Fact 0.493: Miss Laura Mabel Francatelli boarded at Cherbourg.
  Fact 0.494: Miss Laura Mabel Francatelli's destination is New York City.
  Fact 0.495: Dulles, Mr. William Crothers was 39 years old.
  Fact 0.496: Dulles, Mr. William Crothers is from Philadelphia, Pennsylvania, US.
  Fact 0.497: Dulles, Mr. William Crothers boarded at Cherbourg.
  Fact 0.498: Dulles, Mr. William Crothers's destination is Philadelphia, Pennsylvania, US.
  Fact 0.499: Dulles, Mr. William Crothers has 133 in the lifeboat or body column.
  Fact 0.500: Eustis, Miss Elizabeth Mussey was 54 years old.
  Fact 0.501: Eustis, Miss Elizabeth Mussey is from Brookline, Massachusetts, US.
  Fact 0.502: Eustis, Miss Elizabeth Mussey boarded at Cherbourg.
  Fact 0.503: Eustis, Miss Elizabeth Mussey's destination is Brookline, Massachusetts, US.
  Fact 0.504: Evans, Miss Edith Corse was 36 years old.
  Fact 0.505: Evans, Miss Edith Corse is from New York City.
  Fact 0.506: Evans, Miss Edith Corse boarded at Cherbourg.
  Fact 0.507: Evans, Miss Edith Corse's destination is New York City.
  Fact 0.508: Flegenheim, Mrs. Antoinette (née Wendt) was 48 years old.
  Fact 0.509: Flegenheim, Mrs. Antoinette (née Wendt) is from New York City.
  Fact 0.510: Flegenheim, Mrs. Antoinette (née Wendt) boarded at Cherbourg.
  Fact 0.511: Flegenheim, Mrs. Antoinette (née Wendt)'s destination is New York City.
  Fact 0.512: Flegenheim, Mrs. Antoinette (née Wendt) has 7 in the lifeboat or body column.
  Fact 0.513: Flynn, Mr. John Irwin was 36 years old.
  Fact 0.514: Flynn, Mr. John Irwin is from Brooklyn, New York, US.
  Fact 0.515: Flynn, Mr. John Irwin boarded at Southampton.
  Fact 0.516: Flynn, Mr. John Irwin's destination is Brooklyn, New York, US.
  Fact 0.517: Flynn, Mr. John Irwin has 5 in the lifeboat or body column.
  Fact 0.518: Foreman, Mr. Benjamin Laventall was 30 years old.
  Fact 0.519: Foreman, Mr. Benjamin Laventall is from New York City.
  Fact 0.520: Foreman, Mr. Benjamin Laventall boarded at Southampton.
  Fact 0.521: Foreman, Mr. Benjamin Laventall's destination is New York City.
  Fact 0.522: Fortune, Mr. Mark was 64 years old.
  Fact 0.523: Fortune, Mr. Mark is from Winnipeg, Manitoba, Canada.
  Fact 0.524: Fortune, Mr. Mark boarded at Southampton.
  Fact 0.525: Fortune, Mr. Mark's destination is Winnipeg, Manitoba, Canada.
  Fact 0.526: Fortune, Mrs. Mary (née McDougald) was 60 years old.
  Fact 0.527: Fortune, Mrs. Mary (née McDougald) is from Winnipeg, Manitoba, Canada.
  Fact 0.528: Fortune, Mrs. Mary (née McDougald) boarded at Southampton.
  Fact 0.529: Fortune, Mrs. Mary (née McDougald)'s destination is Winnipeg, Manitoba, Canada.
  Fact 0.530: Fortune, Mrs. Mary (née McDougald) has 10 in the lifeboat or body column.
  Fact 0.531: Fortune, Miss Ethel Flora was 28 years old.
  Fact 0.532: Fortune, Miss Ethel Flora is from Winnipeg, Manitoba, Canada.
  Fact 0.533: Fortune, Miss Ethel Flora boarded at Southampton.
  Fact 0.534: Fortune, Miss Ethel Flora's destination is Winnipeg, Manitoba, Canada.
  Fact 0.535: Fortune, Miss Ethel Flora has 10 in the lifeboat or body column.
  Fact 0.536: Fortune, Miss Alice Elizabeth was 24 years old.
  Fact 0.537: Fortune, Miss Alice Elizabeth is from Winnipeg, Manitoba, Canada.
  Fact 0.538: Fortune, Miss Alice Elizabeth boarded at Southampton.
  Fact 0.539: Fortune, Miss Alice Elizabeth's destination is Winnipeg, Manitoba, Canada.
  Fact 0.540: Fortune, Miss Alice Elizabeth has 10 in the lifeboat or body column.
  Fact 0.541: Fortune, Miss Mabel Helen was 23 years old.
  Fact 0.542: Fortune, Miss Mabel Helen is from Winnipeg, Manitoba, Canada.
  Fact 0.543: Fortune, Miss Mabel Helen boarded at Southampton.
  Fact 0.544: Fortune, Miss Mabel Helen's destination is Winnipeg, Manitoba, Canada.
  Fact 0.545: Fortune, Miss Mabel Helen has 10 in the lifeboat or body column.
  Fact 0.546: Fortune, Mr. Charles Alexander was 19 years old.
  Fact 0.547: Fortune, Mr. Charles Alexander is from Winnipeg, Manitoba, Canada.
  Fact 0.548: Fortune, Mr. Charles Alexander boarded at Southampton.
  Fact 0.549: Fortune, Mr. Charles Alexander's destination is Winnipeg, Manitoba, Canada.
  Fact 0.550: Franklin, Mr. Thomas Parnham was 37 years old.
  Fact 0.551: Franklin, Mr. Thomas Parnham is from London, England, UK.
  Fact 0.552: Franklin, Mr. Thomas Parnham boarded at Southampton.
  Fact 0.553: Franklin, Mr. Thomas Parnham's destination is New York City.
  Fact 0.554: Frauenthal, Dr. Henry William was 49 years old.
  Fact 0.555: Frauenthal, Dr. Henry William is from London, England, UK.
  Fact 0.556: Frauenthal, Dr. Henry William boarded at Southampton.
  Fact 0.557: Frauenthal, Dr. Henry William's destination is New York City.
  Fact 0.558: Frauenthal, Dr. Henry William has 5 in the lifeboat or body column.
  Fact 0.559: Frauenthal, Mrs. Clara (née Heinsheimer) was 42 years old.
  Fact 0.560: Frauenthal, Mrs. Clara (née Heinsheimer) is from London, England, UK.
  Fact 0.561: Frauenthal, Mrs. Clara (née Heinsheimer) boarded at Southampton.
  Fact 0.562: Frauenthal, Mrs. Clara (née Heinsheimer)'s destination is New York City.
  Fact 0.563: Frauenthal, Mrs. Clara (née Heinsheimer) has 5 in the lifeboat or body column.
  Fact 0.564: Frauenthal, Mr. Isaac Gerald was 43 years old.
  Fact 0.565: Frauenthal, Mr. Isaac Gerald is from London, England, UK.
  Fact 0.566: Frauenthal, Mr. Isaac Gerald boarded at Southampton.
  Fact 0.567: Frauenthal, Mr. Isaac Gerald's destination is New York City.
  Fact 0.568: Frauenthal, Mr. Isaac Gerald has 5 in the lifeboat or body column.
  Fact 0.569: Frölicher, Mr. Maximilian Josef was 60 years old.
  Fact 0.570: Frölicher, Mr. Maximilian Josef is from Zürich, Switzerland.
  Fact 0.571: Frölicher, Mr. Maximilian Josef boarded at Cherbourg.
  Fact 0.572: Frölicher, Mr. Maximilian Josef's destination is New York City.
  Fact 0.573: Frölicher, Mr. Maximilian Josef has 5 in the lifeboat or body column.
  Fact 0.574: Frölicher, Mrs. Margaretha Emerentia (née Stehli) was 48 years old.
  Fact 0.575: Frölicher, Mrs. Margaretha Emerentia (née Stehli) is from Zürich, Switzerland.
  Fact 0.576: Frölicher, Mrs. Margaretha Emerentia (née Stehli) boarded at Cherbourg.
  Fact 0.577: Frölicher, Mrs. Margaretha Emerentia (née Stehli)'s destination is New York City.
  Fact 0.578: Frölicher, Mrs. Margaretha Emerentia (née Stehli) has 5 in the lifeboat or body column.
  Fact 0.579: Frölicher-Stehli, Miss Hedwig Margaritha was 22 years old.
  Fact 0.580: Frölicher-Stehli, Miss Hedwig Margaritha is from Zürich, Switzerland.
  Fact 0.581: Frölicher-Stehli, Miss Hedwig Margaritha boarded at Cherbourg.
  Fact 0.582: Frölicher-Stehli, Miss Hedwig Margaritha's destination is New York City.
  Fact 0.583: Frölicher-Stehli, Miss Hedwig Margaritha has 5 in the lifeboat or body column.
  Fact 0.584: Futrelle, Mr. Jacques Heath was 37 years old.
  Fact 0.585: Futrelle, Mr. Jacques Heath is from Scituate, Massachusetts, US.
  Fact 0.586: Futrelle, Mr. Jacques Heath boarded at Southampton.
  Fact 0.587: Futrelle, Mr. Jacques Heath's destination is Scituate, Massachusetts, US.
  Fact 0.588: Futrelle, Mrs. Lily May (née Peel) was 35 years old.
  Fact 0.589: Futrelle, Mrs. Lily May (née Peel) is from Scituate, Massachusetts, US.
  Fact 0.590: Futrelle, Mrs. Lily May (née Peel) boarded at Southampton.
  Fact 0.591: Futrelle, Mrs. Lily May (née Peel)'s destination is Scituate, Massachusetts, US.
  Fact 0.592: Gee, Mr. Arthur H. was 47 years old.
  Fact 0.593: Gee, Mr. Arthur H. is from St. Annes-on-Sea, Lancashire, England, UK.
  Fact 0.594: Gee, Mr. Arthur H. boarded at Southampton.
  Fact 0.595: Gee, Mr. Arthur H.'s destination is Mexico City, Mexico.
  Fact 0.596: Gee, Mr. Arthur H. has 275 in the lifeboat or body column.
  Fact 0.597: Gibson, Mrs. Pauline Caroline (née Boeson) was 44 years old.
  Fact 0.598: Gibson, Mrs. Pauline Caroline (née Boeson) is from New York City.
  Fact 0.599: Gibson, Mrs. Pauline Caroline (née Boeson) boarded at Cherbourg.
  Fact 0.600: Gibson, Mrs. Pauline Caroline (née Boeson)'s destination is New York City.
  Fact 0.601: Gibson, Mrs. Pauline Caroline (née Boeson) has 7 in the lifeboat or body column.
  Fact 0.602: Gibson, Miss Dorothy Winifred was 22 years old.
  Fact 0.603: Gibson, Miss Dorothy Winifred is from New York City.
  Fact 0.604: Gibson, Miss Dorothy Winifred boarded at Cherbourg.
  Fact 0.605: Gibson, Miss Dorothy Winifred's destination is New York City.
  Fact 0.606: Gibson, Miss Dorothy Winifred has 7 in the lifeboat or body column.
  Fact 0.607: Goldenberg, Mr. Samuel L. was 47 years old.
  Fact 0.608: Goldenberg, Mr. Samuel L. is from Paris, France.
  Fact 0.609: Goldenberg, Mr. Samuel L. boarded at Cherbourg.
  Fact 0.610: Goldenberg, Mr. Samuel L.'s destination is New York City.
  Fact 0.611: Goldenberg, Mr. Samuel L. has 5 in the lifeboat or body column.
  Fact 0.612: Goldenberg, Mrs. Nella (née Wiggins) was 40 years old.
  Fact 0.613: Goldenberg, Mrs. Nella (née Wiggins) is from Paris, France.
  Fact 0.614: Goldenberg, Mrs. Nella (née Wiggins) boarded at Cherbourg.
  Fact 0.615: Goldenberg, Mrs. Nella (née Wiggins)'s destination is New York City.
  Fact 0.616: Goldenberg, Mrs. Nella (née Wiggins) has 5 in the lifeboat or body column.
  Fact 0.617: Goldschmidt, Mr. George B. was 71 years old.
  Fact 0.618: Goldschmidt, Mr. George B. is from New York City.
  Fact 0.619: Goldschmidt, Mr. George B. boarded at Cherbourg.
  Fact 0.620: Goldschmidt, Mr. George B.'s destination is New York City.
  Fact 0.621: Gracie IV, Colonel Archibald was 53 years old.
  Fact 0.622: Gracie IV, Colonel Archibald is from Washington, D.C., US.
  Fact 0.623: Gracie IV, Colonel Archibald boarded at Southampton.
  Fact 0.624: Gracie IV, Colonel Archibald's destination is Washington, D.C., US.
  Fact 0.625: Graham, Mr. George Edward was 38 years old.
  Fact 0.626: Graham, Mr. George Edward is from Winnipeg, Manitoba, Canada.
  Fact 0.627: Graham, Mr. George Edward boarded at Southampton.
  Fact 0.628: Graham, Mr. George Edward's destination is Winnipeg, Manitoba, Canada.
  Fact 0.629: Graham, Mr. George Edward has 147 in the lifeboat or body column.
  Fact 0.630: Graham, Mrs. Edith Ware (née Junkins) was 59 years old.
  Fact 0.631: Graham, Mrs. Edith Ware (née Junkins) is from Greenwich, Connecticut, US.
  Fact 0.632: Graham, Mrs. Edith Ware (née Junkins) boarded at Southampton.
  Fact 0.633: Graham, Mrs. Edith Ware (née Junkins)'s destination is Greenwich, Connecticut, US.
  Fact 0.634: Graham, Miss Margaret Edith was 19 years old.
  Fact 0.635: Graham, Miss Margaret Edith is from Greenwich, Connecticut, US.
  Fact 0.636: Graham, Miss Margaret Edith boarded at Southampton.
  Fact 0.637: Graham, Miss Margaret Edith's destination is Greenwich, Connecticut, US.
  Fact 0.638: Miss Elizabeth Weed Shutes was 40 years old.
  Fact 0.639: Miss Elizabeth Weed Shutes is listed as the governess.
  Fact 0.640: Miss Elizabeth Weed Shutes is from Greenwich, Connecticut, US.
  Fact 0.641: Miss Elizabeth Weed Shutes boarded at Southampton.
  Fact 0.642: Miss Elizabeth Weed Shutes's destination is Greenwich, Connecticut, US.
  Fact 0.643: Greenfield, Mrs. Blanche (née Strouse) was 45 years old.
  Fact 0.644: Greenfield, Mrs. Blanche (née Strouse) is from New York City.
  Fact 0.645: Greenfield, Mrs. Blanche (née Strouse) boarded at Cherbourg.
  Fact 0.646: Greenfield, Mrs. Blanche (née Strouse)'s destination is New York City.
  Fact 0.647: Greenfield, Mrs. Blanche (née Strouse) has 7 in the lifeboat or body column.
  Fact 0.648: Greenfield, Mr. William Bertram was 23 years old.
  Fact 0.649: Greenfield, Mr. William Bertram is from New York City.
  Fact 0.650: Greenfield, Mr. William Bertram boarded at Cherbourg.
  Fact 0.651: Greenfield, Mr. William Bertram's destination is New York City.
  Fact 0.652: Greenfield, Mr. William Bertram has 7 in the lifeboat or body column.
  Fact 0.653: Guggenheim, Mr. Benjamin was 46 years old.
  Fact 0.654: Guggenheim, Mr. Benjamin is from Paris, France.
  Fact 0.655: Guggenheim, Mr. Benjamin boarded at Cherbourg.
  Fact 0.656: Guggenheim, Mr. Benjamin's destination is New York City.
  Fact 0.657: Mr. Victor Giglio was 24 years old.
  Fact 0.658: Mr. Victor Giglio is listed as the valet.
  Fact 0.659: Mr. Victor Giglio is from Paris, France.
  Fact 0.660: Mr. Victor Giglio boarded at Cherbourg.
  Fact 0.661: Mr. Victor Giglio's destination is New York City.
  Fact 0.662: Mr. René Pernot was 39 years old.
  Fact 0.663: Mr. René Pernot is listed as the chauffeur.
  Fact 0.664: Mr. René Pernot is from Paris, France.
  Fact 0.665: Mr. René Pernot boarded at Cherbourg.
  Fact 0.666: Mr. René Pernot's destination is New York City.
  Fact 0.667: Harder, Mr. George Achilles was 25 years old.
  Fact 0.668: Harder, Mr. George Achilles is from New York City.
  Fact 0.669: Harder, Mr. George Achilles boarded at Cherbourg.
  Fact 0.670: Harder, Mr. George Achilles's destination is New York City.
  Fact 0.671: Harder, Mr. George Achilles has 5 in the lifeboat or body column.
  Fact 0.672: Harder, Mrs. Dorothy (née Annan) was 21 years old.
  Fact 0.673: Harder, Mrs. Dorothy (née Annan) is from New York City.
  Fact 0.674: Harder, Mrs. Dorothy (née Annan) boarded at Cherbourg.
  Fact 0.675: Harder, Mrs. Dorothy (née Annan)'s destination is New York City.
  Fact 0.676: Harder, Mrs. Dorothy (née Annan) has 5 in the lifeboat or body column.
  Fact 0.677: Harper, Mr. Henry Sleeper was 48 years old.
  Fact 0.678: Harper, Mr. Henry Sleeper is from New York City.
  Fact 0.679: Harper, Mr. Henry Sleeper boarded at Cherbourg.
  Fact 0.680: Harper, Mr. Henry Sleeper's destination is New York City.
  Fact 0.681: Mr. Hammad Hassab was 27 years old.
  Fact 0.682: Mr. Hammad Hassab is listed as the dragoman.
  Fact 0.683: Mr. Hammad Hassab is from Cairo, Egypt.
  Fact 0.684: Mr. Hammad Hassab boarded at Cherbourg.
  Fact 0.685: Mr. Hammad Hassab's destination is New York City.
  Fact 0.686: Harper, Mrs. Myna (née Haxtun) was 49 years old.
  Fact 0.687: Harper, Mrs. Myna (née Haxtun) is from New York City.
  Fact 0.688: Harper, Mrs. Myna (née Haxtun) boarded at Cherbourg.
  Fact 0.689: Harper, Mrs. Myna (née Haxtun)'s destination is New York City.
  Fact 0.690: Harris, Mr. Henry Birkhardt was 45 years old.
  Fact 0.691: Harris, Mr. Henry Birkhardt is from New York City.
  Fact 0.692: Harris, Mr. Henry Birkhardt boarded at Southampton.
  Fact 0.693: Harris, Mr. Henry Birkhardt's destination is New York City.
  Fact 0.694: Harris, Mrs. Irene (née Wallach) was 35 years old.
  Fact 0.695: Harris, Mrs. Irene (née Wallach) is from New York City.
  Fact 0.696: Harris, Mrs. Irene (née Wallach) boarded at Southampton.
  Fact 0.697: Harris, Mrs. Irene (née Wallach)'s destination is New York City.
  Fact 0.698: Hawksford, Mr. Walter James was 45 years old.
  Fact 0.699: Hawksford, Mr. Walter James is from Kingston, Surrey, England, UK.
  Fact 0.700: Hawksford, Mr. Walter James boarded at Southampton.
  Fact 0.701: Hawksford, Mr. Walter James's destination is New York City.
  Fact 0.702: Hays, Mr. Charles Melville was 55 years old.
  Fact 0.703: Hays, Mr. Charles Melville is from Montreal, Quebec, Canada.
  Fact 0.704: Hays, Mr. Charles Melville boarded at Southampton.
  Fact 0.705: Hays, Mr. Charles Melville's destination is Montreal, Quebec, Canada.
  Fact 0.706: Hays, Mr. Charles Melville has 307 in the lifeboat or body column.
  Fact 0.707: Mr. Vivian Ponsonby Payne was 22 years old.
  Fact 0.708: Mr. Vivian Ponsonby Payne is listed as the clerk.
  Fact 0.709: Mr. Vivian Ponsonby Payne is from Montreal, Quebec, Canada.
  Fact 0.710: Mr. Vivian Ponsonby Payne boarded at Southampton.
  Fact 0.711: Mr. Vivian Ponsonby Payne's destination is Montreal, Quebec, Canada.
  Fact 0.712: Hays, Mrs. Clara Jennings (née Grigg) was 52 years old.
  Fact 0.713: Hays, Mrs. Clara Jennings (née Grigg) is from Montreal, Quebec, Canada.
  Fact 0.714: Hays, Mrs. Clara Jennings (née Grigg) boarded at Southampton.
  Fact 0.715: Hays, Mrs. Clara Jennings (née Grigg)'s destination is Montreal, Quebec, Canada.
  Fact 0.716: Miss Mary Anne Perreault was 33 years old.
  Fact 0.717: Miss Mary Anne Perreault is listed as the maid.
  Fact 0.718: Miss Mary Anne Perreault is from Montreal, Quebec, Canada.
  Fact 0.719: Miss Mary Anne Perreault boarded at Southampton.
  Fact 0.720: Miss Mary Anne Perreault's destination is Montreal, Quebec, Canada.
  Fact 0.721: Hays, Miss Margaret Bechstein was 24 years old.
  Fact 0.722: Hays, Miss Margaret Bechstein is from New York City.
  Fact 0.723: Hays, Miss Margaret Bechstein boarded at Cherbourg.
  Fact 0.724: Hays, Miss Margaret Bechstein's destination is New York City.
  Fact 0.725: Hays, Miss Margaret Bechstein has 7 in the lifeboat or body column.
  Fact 0.726: Head, Mr. Christopher was 42 years old.
  Fact 0.727: Head, Mr. Christopher is from Chelsea, London, England, UK.
  Fact 0.728: Head, Mr. Christopher boarded at Southampton.
  Fact 0.729: Head, Mr. Christopher's destination is New York City.
  Fact 0.730: Hilliard, Mr. Herbert Henry was 44 years old.
  Fact 0.731: Hilliard, Mr. Herbert Henry is from Brighton, Massachusetts, US.
  Fact 0.732: Hilliard, Mr. Herbert Henry boarded at Southampton.
  Fact 0.733: Hilliard, Mr. Herbert Henry's destination is Brighton, Massachusetts, US.
  Fact 0.734: Hipkins, Mr. William Edward was 55 years old.
  Fact 0.735: Hipkins, Mr. William Edward is from Birmingham, West Midlands, England, UK.
  Fact 0.736: Hipkins, Mr. William Edward boarded at Southampton.
  Fact 0.737: Hipkins, Mr. William Edward's destination is New York City.
  Fact 0.738: Hippach, Mrs. Ida Sophia (née Fischer) was 44 years old.
  Fact 0.739: Hippach, Mrs. Ida Sophia (née Fischer) is from Chicago, Illinois, US.
  Fact 0.740: Hippach, Mrs. Ida Sophia (née Fischer) boarded at Cherbourg.
  Fact 0.741: Hippach, Mrs. Ida Sophia (née Fischer)'s destination is Chicago, Illinois, US.
  Fact 0.742: Hippach, Miss Jean Gertrude was 17 years old.
  Fact 0.743: Hippach, Miss Jean Gertrude is from Chicago, Illinois, US.
  Fact 0.744: Hippach, Miss Jean Gertrude boarded at Cherbourg.
  Fact 0.745: Hippach, Miss Jean Gertrude's destination is Chicago, Illinois, US.
  Fact 0.746: Hogeboom, Mrs. Anna Louisa (née Andrews) was 51 years old.
  Fact 0.747: Hogeboom, Mrs. Anna Louisa (née Andrews) is from Hudson, New York, US.
  Fact 0.748: Hogeboom, Mrs. Anna Louisa (née Andrews) boarded at Cherbourg.
  Fact 0.749: Hogeboom, Mrs. Anna Louisa (née Andrews)'s destination is Hudson, New York, US.
  Fact 0.750: Hogeboom, Mrs. Anna Louisa (née Andrews) has 10 in the lifeboat or body column.
  Fact 0.751: Holverson, Mr. Alexander Oskar was 42 years old.
  Fact 0.752: Holverson, Mr. Alexander Oskar is from New York City.
  Fact 0.753: Holverson, Mr. Alexander Oskar boarded at Southampton.
  Fact 0.754: Holverson, Mr. Alexander Oskar's destination is New York City.
  Fact 0.755: Holverson, Mr. Alexander Oskar has 38 in the lifeboat or body column.
  Fact 0.756: Holverson, Mrs. Mary Aline (née Towner) was 35 years old.
  Fact 0.757: Holverson, Mrs. Mary Aline (née Towner) is from New York City.
  Fact 0.758: Holverson, Mrs. Mary Aline (née Towner) boarded at Southampton.
  Fact 0.759: Holverson, Mrs. Mary Aline (née Towner)'s destination is New York City.
  Fact 0.760: Holverson, Mrs. Mary Aline (née Towner) has 8 in the lifeboat or body column.
  Fact 0.761: Homer, Mr. Harry (alias E. Haven) was 40 years old.
  Fact 0.762: Homer, Mr. Harry (alias E. Haven) is from Indianapolis, Indiana, US.
  Fact 0.763: Homer, Mr. Harry (alias E. Haven) boarded at Southampton.
  Fact 0.764: Homer, Mr. Harry (alias E. Haven)'s destination is Indianapolis, Indiana, US.
  Fact 0.765: Homer, Mr. Harry (alias E. Haven) has 15 in the lifeboat or body column.
  Fact 0.766: Hoyt, Mr. Frederick Maxfield was 35 years old.
  Fact 0.767: Hoyt, Mr. Frederick Maxfield is from New York City.
  Fact 0.768: Hoyt, Mr. Frederick Maxfield boarded at Southampton.
  Fact 0.769: Hoyt, Mr. Frederick Maxfield's destination is Stamford, Connecticut, US.
  Fact 0.770: Hoyt, Mrs. Jane Anne (née Forby) was 31 years old.
  Fact 0.771: Hoyt, Mrs. Jane Anne (née Forby) is from New York City.
  Fact 0.772: Hoyt, Mrs. Jane Anne (née Forby) boarded at Southampton.
  Fact 0.773: Hoyt, Mrs. Jane Anne (née Forby)'s destination is Stamford, Connecticut, US.
  Fact 0.774: Hoyt, Mr. William Fisher was 42 years old.
  Fact 0.775: Hoyt, Mr. William Fisher is from New York City.
  Fact 0.776: Hoyt, Mr. William Fisher boarded at Cherbourg.
  Fact 0.777: Hoyt, Mr. William Fisher's destination is New York City.
  Fact 0.778: Hoyt, Mr. William Fisher has 14 in the lifeboat or body column.
  Fact 0.779: Isham, Miss Ann Elizabeth was 50 years old.
  Fact 0.780: Isham, Miss Ann Elizabeth is from Chicago, Illinois, US.
  Fact 0.781: Isham, Miss Ann Elizabeth boarded at Cherbourg.
  Fact 0.782: Isham, Miss Ann Elizabeth's destination is Chicago, Illinois, US.
  Fact 0.783: Ismay, Mr. Joseph Bruce was 49 years old.
  Fact 0.784: Ismay, Mr. Joseph Bruce is from Liverpool, Merseyside, England, UK.
  Fact 0.785: Ismay, Mr. Joseph Bruce boarded at Southampton.
  Fact 0.786: Ismay, Mr. Joseph Bruce's destination is New York City.
  Fact 0.787: Mr. John Richard Fry was 39 years old.
  Fact 0.788: Mr. John Richard Fry is listed as the valet.
  Fact 0.789: Mr. John Richard Fry is from Liverpool, Merseyside, England, UK.
  Fact 0.790: Mr. John Richard Fry boarded at Southampton.
  Fact 0.791: Mr. John Richard Fry's destination is New York City.
  Fact 0.792: Mr. William Henry Harrison was 45 years old.
  Fact 0.793: Mr. William Henry Harrison is listed as the secretary.
  Fact 0.794: Mr. William Henry Harrison is from Wallasey, Merseyside, England, UK.
  Fact 0.795: Mr. William Henry Harrison boarded at Southampton.
  Fact 0.796: Mr. William Henry Harrison's destination is New York City.
  Fact 0.797: Mr. William Henry Harrison has 110 in the lifeboat or body column.
  Fact 0.798: Johnson, Mrs. Madeline Eliza (née Austin) was 40 years old.
  Fact 0.799: Johnson, Mrs. Madeline Eliza (née Austin) is from London, England, UK.
  Fact 0.800: Johnson, Mrs. Madeline Eliza (née Austin) boarded at Southampton.
  Fact 0.801: Johnson, Mrs. Madeline Eliza (née Austin)'s destination is New York, New York, US.
  Fact 0.802: Johnson, Mrs. Madeline Eliza (née Austin) has 6 in the lifeboat or body column.
  Fact 0.803: Johnson (later changed to Langston), Mr. Samuel James was 10 years old.
  Fact 0.804: Johnson (later changed to Langston), Mr. Samuel James is from London, England, UK.
  Fact 0.805: Johnson (later changed to Langston), Mr. Samuel James boarded at Southampton.
  Fact 0.806: Johnson (later changed to Langston), Mr. Samuel James's destination is New York, New York, US.
  Fact 0.807: Jones, Mr. Charles Cresson was 46 years old.
  Fact 0.808: Jones, Mr. Charles Cresson is from Bennington, Vermont, US.
  Fact 0.809: Jones, Mr. Charles Cresson boarded at Southampton.
  Fact 0.810: Jones, Mr. Charles Cresson's destination is Bennington, Vermont, US.
  Fact 0.811: Jones, Mr. Charles Cresson has 80 in the lifeboat or body column.
  Fact 0.812: Julian, Mr. Henry Forbes was 50 years old.
  Fact 0.813: Julian, Mr. Henry Forbes is from Torquay, Devon, England, UK.
  Fact 0.814: Julian, Mr. Henry Forbes boarded at Southampton.
  Fact 0.815: Julian, Mr. Henry Forbes's destination is San Francisco, US.
  Fact 0.816: Kent, Mr. Edward Austin was 58 years old.
  Fact 0.817: Kent, Mr. Edward Austin is from Buffalo, New York, US.
  Fact 0.818: Kent, Mr. Edward Austin boarded at Cherbourg.
  Fact 0.819: Kent, Mr. Edward Austin's destination is Buffalo, New York, US.
  Fact 0.820: Kent, Mr. Edward Austin has 258 in the lifeboat or body column.
  Fact 0.821: Kenyon, Mr. Frederick R. was 41 years old.
  Fact 0.822: Kenyon, Mr. Frederick R. is from Pittsburgh, Pennsylvania, US.
  Fact 0.823: Kenyon, Mr. Frederick R. boarded at Southampton.
  Fact 0.824: Kenyon, Mr. Frederick R.'s destination is Pittsburgh, Pennsylvania, US.
  Fact 0.825: Kenyon, Mrs. Marion (née Stauffer) was 31 years old.
  Fact 0.826: Kenyon, Mrs. Marion (née Stauffer) is from Pittsburgh, Pennsylvania, US.
  Fact 0.827: Kenyon, Mrs. Marion (née Stauffer) boarded at Southampton.
  Fact 0.828: Kenyon, Mrs. Marion (née Stauffer)'s destination is Pittsburgh, Pennsylvania, US.
  Fact 0.829: Kenyon, Mrs. Marion (née Stauffer) has 8 in the lifeboat or body column.
  Fact 0.830: Kimball, Mr. Edwin Nelson Jr. was 42 years old.
  Fact 0.831: Kimball, Mr. Edwin Nelson Jr. is from Boston, Massachusetts, US.
  Fact 0.832: Kimball, Mr. Edwin Nelson Jr. boarded at Southampton.
  Fact 0.833: Kimball, Mr. Edwin Nelson Jr.'s destination is Boston, Massachusetts, US.
  Fact 0.834: Kimball, Mr. Edwin Nelson Jr. has 5 in the lifeboat or body column.
  Fact 0.835: Kimball, Mrs. Gertrude (née Parsons) was 45 years old.
  Fact 0.836: Kimball, Mrs. Gertrude (née Parsons) is from Boston, Massachusetts, US.
  Fact 0.837: Kimball, Mrs. Gertrude (née Parsons) boarded at Southampton.
  Fact 0.838: Kimball, Mrs. Gertrude (née Parsons)'s destination is Boston, Massachusetts, US.
  Fact 0.839: Kimball, Mrs. Gertrude (née Parsons) has 5 in the lifeboat or body column.
  Fact 0.840: Klaber, Mr. Herman was 45 years old.
  Fact 0.841: Klaber, Mr. Herman is from Portland, Oregon, US.
  Fact 0.842: Klaber, Mr. Herman boarded at Southampton.
  Fact 0.843: Klaber, Mr. Herman's destination is Portland, Oregon, US.
  Fact 0.844: Langston, Ms. Maxine Jane was 25 years old.
  Fact 0.845: Langston, Ms. Maxine Jane is from Duncansville, Pennsylvania, US.
  Fact 0.846: Langston, Ms. Maxine Jane boarded at Southampton.
  Fact 0.847: Langston, Ms. Maxine Jane's destination is Duncansivlle, Pennsylvania, US.
  Fact 0.848: Lambert-Williams, Mr. Fletcher Fellows was 43 years old.
  Fact 0.849: Lambert-Williams, Mr. Fletcher Fellows is from London, England, UK.
  Fact 0.850: Lambert-Williams, Mr. Fletcher Fellows boarded at Southampton.
  Fact 0.851: Lambert-Williams, Mr. Fletcher Fellows's destination is Newark, New Jersey, US.
  Fact 0.852: Leader, Dr. Alice (née Farnham) was 49 years old.
  Fact 0.853: Leader, Dr. Alice (née Farnham) is from New York City.
  Fact 0.854: Leader, Dr. Alice (née Farnham) boarded at Southampton.
  Fact 0.855: Leader, Dr. Alice (née Farnham)'s destination is New York City.
  Fact 0.856: Leader, Dr. Alice (née Farnham) has 8 in the lifeboat or body column.
  Fact 0.857: Leslie, Lucy Noël Martha, Countess of Rothes (née Dyer-Edwardes) was 27 years old.
  Fact 0.858: Leslie, Lucy Noël Martha, Countess of Rothes (née Dyer-Edwardes) is from Vancouver, British Columbia, Canada.
  Fact 0.859: Leslie, Lucy Noël Martha, Countess of Rothes (née Dyer-Edwardes) boarded at Southampton.
  Fact 0.860: Leslie, Lucy Noël Martha, Countess of Rothes (née Dyer-Edwardes)'s destination is Vancouver, British Columbia, Canada.
  Fact 0.861: Leslie, Lucy Noël Martha, Countess of Rothes (née Dyer-Edwardes) has 8 in the lifeboat or body column.
  Fact 0.862: Miss Roberta Elizabeth Mary "Cissy" Maioni was 20 years old.
  Fact 0.863: Miss Roberta Elizabeth Mary "Cissy" Maioni is listed as the maid.
  Fact 0.864: Miss Roberta Elizabeth Mary "Cissy" Maioni is from Vancouver, British Columbia, Canada.
  Fact 0.865: Miss Roberta Elizabeth Mary "Cissy" Maioni boarded at Southampton.
  Fact 0.866: Miss Roberta Elizabeth Mary "Cissy" Maioni's destination is Vancouver, British Columbia, Canada.
  Fact 0.867: Miss Roberta Elizabeth Mary "Cissy" Maioni has 8 in the lifeboat or body column.
  Fact 0.868: Lewy, Mr. Ervin G. was 31 years old.
  Fact 0.869: Lewy, Mr. Ervin G. is from Chicago, Illinois, US.
  Fact 0.870: Lewy, Mr. Ervin G. boarded at Cherbourg.
  Fact 0.871: Lewy, Mr. Ervin G.'s destination is Chicago, Illinois, US.
  Fact 0.872: Lindeberg-Lind, Mr. Erik Gustav (alias Edward Lingrey) was 42 years old.
  Fact 0.873: Lindeberg-Lind, Mr. Erik Gustav (alias Edward Lingrey) is from Jordanstorp, Södermanland, Sweden.
  Fact 0.874: Lindeberg-Lind, Mr. Erik Gustav (alias Edward Lingrey) boarded at Southampton.
  Fact 0.875: Lindeberg-Lind, Mr. Erik Gustav (alias Edward Lingrey)'s destination is New York City.
  Fact 0.876: Lindström, Mrs. Sigrid (née Posse) was 55 years old.
  Fact 0.877: Lindström, Mrs. Sigrid (née Posse) is from Stockholm, Sweden.
  Fact 0.878: Lindström, Mrs. Sigrid (née Posse) boarded at Cherbourg.
  Fact 0.879: Lindström, Mrs. Sigrid (née Posse)'s destination is New York City.
  Fact 0.880: Lindström, Mrs. Sigrid (née Posse) has 6 in the lifeboat or body column.
  Fact 0.881: Lines, Mrs. Elizabeth Lindsey (née James) was 50 years old.
  Fact 0.882: Lines, Mrs. Elizabeth Lindsey (née James) is from Paris, France.
  Fact 0.883: Lines, Mrs. Elizabeth Lindsey (née James) boarded at Cherbourg.
  Fact 0.884: Lines, Mrs. Elizabeth Lindsey (née James)'s destination is Hanover, New Hampshire, US.
  Fact 0.885: Lines, Mrs. Elizabeth Lindsey (née James) has 9 in the lifeboat or body column.
  Fact 0.886: Lines, Miss Mary Conover was 16 years old.
  Fact 0.887: Lines, Miss Mary Conover is from Paris, France.
  Fact 0.888: Lines, Miss Mary Conover boarded at Cherbourg.
  Fact 0.889: Lines, Miss Mary Conover's destination is Hanover, New Hampshire, US.
  Fact 0.890: Lines, Miss Mary Conover has 9 in the lifeboat or body column.
  Fact 0.891: Long, Mr. Milton Clyde was 29 years old.
  Fact 0.892: Long, Mr. Milton Clyde is from Springfield, Massachusetts, US.
  Fact 0.893: Long, Mr. Milton Clyde boarded at Southampton.
  Fact 0.894: Long, Mr. Milton Clyde's destination is Springfield, Massachusetts, US.
  Fact 0.895: Long, Mr. Milton Clyde has 126 in the lifeboat or body column.
  Fact 0.896: Longley, Miss Gretchen Fiske was 21 years old.
  Fact 0.897: Longley, Miss Gretchen Fiske is from Hudson, New York, US.
  Fact 0.898: Longley, Miss Gretchen Fiske boarded at Cherbourg.
  Fact 0.899: Longley, Miss Gretchen Fiske's destination is Hudson, New York, US.
  Fact 0.900: Longley, Miss Gretchen Fiske has 10 in the lifeboat or body column.
  Fact 0.901: Loring, Mr. Joseph Holland was 30 years old.
  Fact 0.902: Loring, Mr. Joseph Holland is from London, England, UK.
  Fact 0.903: Loring, Mr. Joseph Holland boarded at Southampton.
  Fact 0.904: Loring, Mr. Joseph Holland's destination is New York City.
  Fact 0.905: Madill, Miss Georgette Alexandra was 16 years old.
  Fact 0.906: Madill, Miss Georgette Alexandra is from St. Louis, Missouri, US.
  Fact 0.907: Madill, Miss Georgette Alexandra boarded at Southampton.
  Fact 0.908: Madill, Miss Georgette Alexandra's destination is St. Louis, Missouri, US.
  Fact 0.909: Maguire, Mr. John Edward was 30 years old.
  Fact 0.910: Maguire, Mr. John Edward is from Brockton, Massachusetts, US.
  Fact 0.911: Maguire, Mr. John Edward boarded at Southampton.
  Fact 0.912: Maguire, Mr. John Edward's destination is Brockton, Massachusetts, US.
  Fact 0.913: Maréchal, Mr. Pierre, Sr. was 28 years old.
  Fact 0.914: Maréchal, Mr. Pierre, Sr. is from Paris, France.
  Fact 0.915: Maréchal, Mr. Pierre, Sr. boarded at Cherbourg.
  Fact 0.916: Maréchal, Mr. Pierre, Sr.'s destination is New York City.
  Fact 0.917: Maréchal, Mr. Pierre, Sr. has 7 in the lifeboat or body column.
  Fact 0.918: Marvin, Mr. Daniel Warner was 18 years old.
  Fact 0.919: Marvin, Mr. Daniel Warner is from New York City.
  Fact 0.920: Marvin, Mr. Daniel Warner boarded at Southampton.
  Fact 0.921: Marvin, Mr. Daniel Warner's destination is New York City.
  Fact 0.922: Marvin, Mrs. Mary Graham Carmichael (née Farquarson) was 18 years old.
  Fact 0.923: Marvin, Mrs. Mary Graham Carmichael (née Farquarson) is from New York City.
  Fact 0.924: Marvin, Mrs. Mary Graham Carmichael (née Farquarson) boarded at Southampton.
  Fact 0.925: Marvin, Mrs. Mary Graham Carmichael (née Farquarson)'s destination is New York City.
  Fact 0.926: Marvin, Mrs. Mary Graham Carmichael (née Farquarson) has 10 in the lifeboat or body column.
  Fact 0.927: Mayné, Miss Bertha Antonine was 24 years old.
  Fact 0.928: Mayné, Miss Bertha Antonine is from Brussels, Belgium.
  Fact 0.929: Mayné, Miss Bertha Antonine boarded at Cherbourg.
  Fact 0.930: Mayné, Miss Bertha Antonine's destination is Montreal, Quebec, Canada.
  Fact 0.931: Mayné, Miss Bertha Antonine has 6 in the lifeboat or body column.
  Fact 0.932: McCaffry, Mr. Thomas Francis was 46 years old.
  Fact 0.933: McCaffry, Mr. Thomas Francis is from Vancouver, British Columbia, Canada.
  Fact 0.934: McCaffry, Mr. Thomas Francis boarded at Southampton.
  Fact 0.935: McCaffry, Mr. Thomas Francis's destination is Vancouver, British Columbia, Canada.
  Fact 0.936: McCaffry, Mr. Thomas Francis has 292 in the lifeboat or body column.
  Fact 0.937: McCarthy, Mr. Timothy J. was 54 years old.
  Fact 0.938: McCarthy, Mr. Timothy J. is from Dorchester, Massachusetts, US.
  Fact 0.939: McCarthy, Mr. Timothy J. boarded at Southampton.
  Fact 0.940: McCarthy, Mr. Timothy J.'s destination is Dorchester, Massachusetts, US.
  Fact 0.941: McCarthy, Mr. Timothy J. has 175 in the lifeboat or body column.
  Fact 0.942: McGough, Mr. James Robert was 35 years old.
  Fact 0.943: McGough, Mr. James Robert is from Philadelphia, Pennsylvania, US.
  Fact 0.944: McGough, Mr. James Robert boarded at Southampton.
  Fact 0.945: McGough, Mr. James Robert's destination is Philadelphia, Pennsylvania, US.
  Fact 0.946: McGough, Mr. James Robert has 7 in the lifeboat or body column.
  Fact 0.947: Meyer, Mr. Edgar Joseph was 28 years old.
  Fact 0.948: Meyer, Mr. Edgar Joseph is from New York City.
  Fact 0.949: Meyer, Mr. Edgar Joseph boarded at Cherbourg.
  Fact 0.950: Meyer, Mr. Edgar Joseph's destination is New York City.
  Fact 0.951: Meyer, Mrs. Leila (née Saks) was 25 years old.
  Fact 0.952: Meyer, Mrs. Leila (née Saks) is from New York City.
  Fact 0.953: Meyer, Mrs. Leila (née Saks) boarded at Cherbourg.
  Fact 0.954: Meyer, Mrs. Leila (née Saks)'s destination is New York City.
  Fact 0.955: Meyer, Mrs. Leila (née Saks) has 6 in the lifeboat or body column.
  Fact 0.956: Millet, Mr. Francis Davis was 65 years old.
  Fact 0.957: Millet, Mr. Francis Davis is from East Bridgewater, Massachusetts, US.
  Fact 0.958: Millet, Mr. Francis Davis boarded at Cherbourg.
  Fact 0.959: Millet, Mr. Francis Davis's destination is East Bridgewater, Massachusetts, US.
  Fact 0.960: Millet, Mr. Francis Davis has 249 in the lifeboat or body column.
  Fact 0.961: Minahan, Dr. William Edward was 44 years old.
  Fact 0.962: Minahan, Dr. William Edward is from Fond du Lac, Wisconsin, US.
  Fact 0.963: Minahan, Dr. William Edward boarded at Southampton.
  Fact 0.964: Minahan, Dr. William Edward's destination is Fond du Lac, Wisconsin, US.
  Fact 0.965: Minahan, Dr. William Edward has 230 in the lifeboat or body column.
  Fact 0.966: Minahan, Mrs. Lillian E. (née Thorpe) was 37 years old.
  Fact 0.967: Minahan, Mrs. Lillian E. (née Thorpe) is from Fond du Lac, Wisconsin, US.
  Fact 0.968: Minahan, Mrs. Lillian E. (née Thorpe) boarded at Southampton.
  Fact 0.969: Minahan, Mrs. Lillian E. (née Thorpe)'s destination is Fond du Lac, Wisconsin, US.
  Fact 0.970: Minahan, Mrs. Lillian E. (née Thorpe) has 14 in the lifeboat or body column.
  Fact 0.971: Minahan, Miss Daisy E. was 33 years old.
  Fact 0.972: Minahan, Miss Daisy E. is from Fond du Lac, Wisconsin, US.
  Fact 0.973: Minahan, Miss Daisy E. boarded at Southampton.
  Fact 0.974: Minahan, Miss Daisy E.'s destination is Fond du Lac, Wisconsin, US.
  Fact 0.975: Minahan, Miss Daisy E. has 14 in the lifeboat or body column.
  Fact 0.976: Mock, Mr. Philipp Edmund was 30 years old.
  Fact 0.977: Mock, Mr. Philipp Edmund is from New York City.
  Fact 0.978: Mock, Mr. Philipp Edmund boarded at Cherbourg.
  Fact 0.979: Mock, Mr. Philipp Edmund's destination is New York City.
  Fact 0.980: Mock, Mr. Philipp Edmund has 11 in the lifeboat or body column.
  Fact 0.981: Molson, Mr. Harry Markland was 55 years old.
  Fact 0.982: Molson, Mr. Harry Markland is from Montreal, Quebec, Canada.
  Fact 0.983: Molson, Mr. Harry Markland boarded at Southampton.
  Fact 0.984: Molson, Mr. Harry Markland's destination is Montreal, Quebec, Canada.
  Fact 0.985: Moore, Mr. Clarence Bloomfield was 47 years old.
  Fact 0.986: Moore, Mr. Clarence Bloomfield is from Washington, D.C., US.
  Fact 0.987: Moore, Mr. Clarence Bloomfield boarded at Southampton.
  Fact 0.988: Moore, Mr. Clarence Bloomfield's destination is Washington, D.C., US.
  Fact 0.989: Mr. Charles Henry Harrington was 37 years old.
  Fact 0.990: Mr. Charles Henry Harrington is listed as the valet.
  Fact 0.991: Mr. Charles Henry Harrington is from Washington, D.C., US.
  Fact 0.992: Mr. Charles Henry Harrington boarded at Southampton.
  Fact 0.993: Mr. Charles Henry Harrington's destination is Washington, D.C., US.
  Fact 0.994: Natsch, Mr. Charles was 36 years old.
  Fact 0.995: Natsch, Mr. Charles is from Brooklyn, New York, US.
  Fact 0.996: Natsch, Mr. Charles boarded at Cherbourg.
  Fact 0.997: Natsch, Mr. Charles's destination is Brooklyn, New York, US.
  Fact 0.998: Newell, Mr. Arthur Webster was 58 years old.
  Fact 0.999: Newell, Mr. Arthur Webster is from Lexington, Massachusetts, US.
  Fact 0.1000: Newell, Mr. Arthur Webster boarded at Cherbourg.
  Fact 0.1001: Newell, Mr. Arthur Webster's destination is Lexington, Massachusetts, US.
  Fact 0.1002: Newell, Mr. Arthur Webster has 122 in the lifeboat or body column.
  Fact 0.1003: Newell, Miss Madeleine was 31 years old.
  Fact 0.1004: Newell, Miss Madeleine is from Lexington, Massachusetts, US.
  Fact 0.1005: Newell, Miss Madeleine boarded at Cherbourg.
  Fact 0.1006: Newell, Miss Madeleine's destination is Lexington, Massachusetts, US.
  Fact 0.1007: Newell, Miss Madeleine has 6 in the lifeboat or body column.
  Fact 0.1008: Newell, Miss Marjorie Anne was 23 years old.
  Fact 0.1009: Newell, Miss Marjorie Anne is from Lexington, Massachusetts, US.
  Fact 0.1010: Newell, Miss Marjorie Anne boarded at Cherbourg.
  Fact 0.1011: Newell, Miss Marjorie Anne's destination is Lexington, Massachusetts, US.
  Fact 0.1012: Newell, Miss Marjorie Anne has 6 in the lifeboat or body column.
  Fact 0.1013: Newsom, Miss Helen Monypeny was 19 years old.
  Fact 0.1014: Newsom, Miss Helen Monypeny is from New York City.
  Fact 0.1015: Newsom, Miss Helen Monypeny boarded at Southampton.
  Fact 0.1016: Newsom, Miss Helen Monypeny's destination is New York City.
  Fact 0.1017: Newsom, Miss Helen Monypeny has 5 in the lifeboat or body column.
  Fact 0.1018: Nicholson, Mr. Arthur Ernest was 64 years old.
  Fact 0.1019: Nicholson, Mr. Arthur Ernest is from Shanklin, Isle of Wight, England, UK.
  Fact 0.1020: Nicholson, Mr. Arthur Ernest boarded at Southampton.
  Fact 0.1021: Nicholson, Mr. Arthur Ernest's destination is New York City.
  Fact 0.1022: Nicholson, Mr. Arthur Ernest has 263 in the lifeboat or body column.
  Fact 0.1023: Nourney, Mr. Alfred was 20 years old.
  Fact 0.1024: Nourney, Mr. Alfred is from Cologne, German Empire.
  Fact 0.1025: Nourney, Mr. Alfred boarded at Cherbourg.
  Fact 0.1026: Nourney, Mr. Alfred's destination is New York City.
  Fact 0.1027: Nourney, Mr. Alfred has 7 in the lifeboat or body column.
  Fact 0.1028: Omont, Mr. Alfred Fernand was 29 years old.
  Fact 0.1029: Omont, Mr. Alfred Fernand is from Le Havre, France.
  Fact 0.1030: Omont, Mr. Alfred Fernand boarded at Cherbourg.
  Fact 0.1031: Omont, Mr. Alfred Fernand's destination is New York City.
  Fact 0.1032: Omont, Mr. Alfred Fernand has 7 in the lifeboat or body column.
  Fact 0.1033: Ostby, Mr. Engelhart Cornelius was 64 years old.
  Fact 0.1034: Ostby, Mr. Engelhart Cornelius is from Providence, Rhode Island, US.
  Fact 0.1035: Ostby, Mr. Engelhart Cornelius boarded at Southampton.
  Fact 0.1036: Ostby, Mr. Engelhart Cornelius's destination is Providence, Rhode Island, US.
  Fact 0.1037: Ostby, Mr. Engelhart Cornelius has 234 in the lifeboat or body column.
  Fact 0.1038: Ostby, Miss Helene Ragnhild was 22 years old.
  Fact 0.1039: Ostby, Miss Helene Ragnhild is from Providence, Rhode Island, US.
  Fact 0.1040: Ostby, Miss Helene Ragnhild boarded at Southampton.
  Fact 0.1041: Ostby, Miss Helene Ragnhild's destination is Providence, Rhode Island, US.
  Fact 0.1042: Ostby, Miss Helene Ragnhild has 5 in the lifeboat or body column.
  Fact 0.1043: Ovies y Rodriguez, Mr. Servando José Florentino was 36 years old.
  Fact 0.1044: Ovies y Rodriguez, Mr. Servando José Florentino is from Havana, Cuba.
  Fact 0.1045: Ovies y Rodriguez, Mr. Servando José Florentino boarded at Cherbourg.
  Fact 0.1046: Ovies y Rodriguez, Mr. Servando José Florentino's destination is Havana, Cuba.
  Fact 0.1047: Ovies y Rodriguez, Mr. Servando José Florentino has 189 in the lifeboat or body column.
  Fact 0.1048: Parr, Mr. William Henry Marsh was 29 years old.
  Fact 0.1049: Parr, Mr. William Henry Marsh is from Belfast, Ireland, UK.
  Fact 0.1050: Parr, Mr. William Henry Marsh boarded at Belfast.
  Fact 0.1051: Parr, Mr. William Henry Marsh's destination is New York City.
  Fact 0.1052: Partner, Mr. Austin was 40 years old.
  Fact 0.1053: Partner, Mr. Austin is from Tolworth, London, England, UK.
  Fact 0.1054: Partner, Mr. Austin boarded at Southampton.
  Fact 0.1055: Partner, Mr. Austin's destination is Toronto, Ontario, Canada.
  Fact 0.1056: Partner, Mr. Austin has 166 in the lifeboat or body column.
  Fact 0.1057: Pears, Mr. Thomas Clinton was 29 years old.
  Fact 0.1058: Pears, Mr. Thomas Clinton is from Isleworth, London, England, UK.
  Fact 0.1059: Pears, Mr. Thomas Clinton boarded at Southampton.
  Fact 0.1060: Pears, Mr. Thomas Clinton's destination is New York City.
  Fact 0.1061: Pears, Mrs. Edith (née Wearne) was 22 years old.
  Fact 0.1062: Pears, Mrs. Edith (née Wearne) is from Isleworth, London, England, UK.
  Fact 0.1063: Pears, Mrs. Edith (née Wearne) boarded at Southampton.
  Fact 0.1064: Pears, Mrs. Edith (née Wearne)'s destination is New York City.
  Fact 0.1065: Pears, Mrs. Edith (née Wearne) has 8 in the lifeboat or body column.
  Fact 0.1066: Peñasco y Castellana, Mr. Victor was 24 years old.
  Fact 0.1067: Peñasco y Castellana, Mr. Victor is from Madrid, Spain.
  Fact 0.1068: Peñasco y Castellana, Mr. Victor boarded at Cherbourg.
  Fact 0.1069: Peñasco y Castellana, Mr. Victor's destination is New York City.
  Fact 0.1070: Peñasco y Castellana, Mrs. Maria Josefa (née Perez de Soto y Vallejo) was 22 years old.
  Fact 0.1071: Peñasco y Castellana, Mrs. Maria Josefa (née Perez de Soto y Vallejo) is from Madrid, Spain.
  Fact 0.1072: Peñasco y Castellana, Mrs. Maria Josefa (née Perez de Soto y Vallejo) boarded at Cherbourg.
  Fact 0.1073: Peñasco y Castellana, Mrs. Maria Josefa (née Perez de Soto y Vallejo)'s destination is New York City.
  Fact 0.1074: Peñasco y Castellana, Mrs. Maria Josefa (née Perez de Soto y Vallejo) has 8 in the lifeboat or body column.
  Fact 0.1075: Doña Fermina Oliva y Ocana was 39 years old.
  Fact 0.1076: Doña Fermina Oliva y Ocana is listed as the maid.
  Fact 0.1077: Doña Fermina Oliva y Ocana is from Madrid, Spain.
  Fact 0.1078: Doña Fermina Oliva y Ocana boarded at Cherbourg.
  Fact 0.1079: Doña Fermina Oliva y Ocana's destination is New York City.
  Fact 0.1080: Doña Fermina Oliva y Ocana has 8 in the lifeboat or body column.
  Fact 0.1081: Peuchen, Major Arthur Godfrey was 52 years old.
  Fact 0.1082: Peuchen, Major Arthur Godfrey is from Toronto, Ontario, Canada.
  Fact 0.1083: Peuchen, Major Arthur Godfrey boarded at Southampton.
  Fact 0.1084: Peuchen, Major Arthur Godfrey's destination is Toronto, Ontario, Canada.
  Fact 0.1085: Peuchen, Major Arthur Godfrey has 6 in the lifeboat or body column.
  Fact 0.1086: Porter, Mr. Walter Chamberlain was 46 years old.
  Fact 0.1087: Porter, Mr. Walter Chamberlain is from Worcester, Massachusetts, US.
  Fact 0.1088: Porter, Mr. Walter Chamberlain boarded at Southampton.
  Fact 0.1089: Porter, Mr. Walter Chamberlain's destination is Worcester, Massachusetts, US.
  Fact 0.1090: Porter, Mr. Walter Chamberlain has 207 in the lifeboat or body column.
  Fact 0.1091: Potter, Mrs. Lily Alexenia (née Wilson) was 56 years old.
  Fact 0.1092: Potter, Mrs. Lily Alexenia (née Wilson) is from Philadelphia, Pennsylvania, US.
  Fact 0.1093: Potter, Mrs. Lily Alexenia (née Wilson) boarded at Cherbourg.
  Fact 0.1094: Potter, Mrs. Lily Alexenia (née Wilson)'s destination is Philadelphia, Pennsylvania, US.
  Fact 0.1095: Potter, Mrs. Lily Alexenia (née Wilson) has 7 in the lifeboat or body column.
  Fact 0.1096: Reuchlin, The Honourable Mr. Johan George was 38 years old.
  Fact 0.1097: Reuchlin, The Honourable Mr. Johan George is from Rotterdam, The Netherlands.
  Fact 0.1098: Reuchlin, The Honourable Mr. Johan George boarded at Southampton.
  Fact 0.1099: Reuchlin, The Honourable Mr. Johan George's destination is New York City.
  Fact 0.1100: Rheims, Mr. George Alexander Lucien was 36 years old.
  Fact 0.1101: Rheims, Mr. George Alexander Lucien is from Paris, France.
  Fact 0.1102: Rheims, Mr. George Alexander Lucien boarded at Southampton.
  Fact 0.1103: Rheims, Mr. George Alexander Lucien's destination is New York City.
  Fact 0.1104: Robert, Mrs. Elisabeth Walton (née McMillan) was 43 years old.
  Fact 0.1105: Robert, Mrs. Elisabeth Walton (née McMillan) is from St. Louis, Missouri, US.
  Fact 0.1106: Robert, Mrs. Elisabeth Walton (née McMillan) boarded at Southampton.
  Fact 0.1107: Robert, Mrs. Elisabeth Walton (née McMillan)'s destination is St. Louis, Missouri, US.
  Fact 0.1108: Miss Emilie Kreuchen was 29 years old.
  Fact 0.1109: Miss Emilie Kreuchen is listed as the maid.
  Fact 0.1110: Miss Emilie Kreuchen is from St. Louis, Missouri, US.
  Fact 0.1111: Miss Emilie Kreuchen boarded at Southampton.
  Fact 0.1112: Miss Emilie Kreuchen's destination is St. Louis, Missouri, US.
  Fact 0.1113: Roebling, Mr. Washington Augustus II was 31 years old.
  Fact 0.1114: Roebling, Mr. Washington Augustus II is from Trenton, New Jersey, US.
  Fact 0.1115: Roebling, Mr. Washington Augustus II boarded at Southampton.
  Fact 0.1116: Roebling, Mr. Washington Augustus II's destination is Trenton, New Jersey, US.
  Fact 0.1117: Romaine, Mr. Charles Hallance (alias C. Rolmane) was 45 years old.
  Fact 0.1118: Romaine, Mr. Charles Hallance (alias C. Rolmane) is from New York City.
  Fact 0.1119: Romaine, Mr. Charles Hallance (alias C. Rolmane) boarded at Southampton.
  Fact 0.1120: Romaine, Mr. Charles Hallance (alias C. Rolmane)'s destination is New York City.
  Fact 0.1121: Romaine, Mr. Charles Hallance (alias C. Rolmane) has 9 in the lifeboat or body column.
  Fact 0.1122: Rood, Mr. Hugh Roscoe was 38 years old.
  Fact 0.1123: Rood, Mr. Hugh Roscoe is from Seattle, Washington, US.
  Fact 0.1124: Rood, Mr. Hugh Roscoe boarded at Southampton.
  Fact 0.1125: Rood, Mr. Hugh Roscoe's destination is Seattle, Washington, US.
  Fact 0.1126: Rosenbaum, Miss Edith Louise was 34 years old.
  Fact 0.1127: Rosenbaum, Miss Edith Louise is from Paris, France.
  Fact 0.1128: Rosenbaum, Miss Edith Louise boarded at Cherbourg.
  Fact 0.1129: Rosenbaum, Miss Edith Louise's destination is Cincinnati, Ohio, US.
  Fact 0.1130: Rosenbaum, Miss Edith Louise has 11 in the lifeboat or body column.
  Fact 0.1131: Rosenshine, Mr. George (alias George Thorne) was 46 years old.
  Fact 0.1132: Rosenshine, Mr. George (alias George Thorne) is from New York City.
  Fact 0.1133: Rosenshine, Mr. George (alias George Thorne) boarded at Cherbourg.
  Fact 0.1134: Rosenshine, Mr. George (alias George Thorne)'s destination is New York City.
  Fact 0.1135: Rosenshine, Mr. George (alias George Thorne) has 16 in the lifeboat or body column.
  Fact 0.1136: Ross, Mr. John Hugo was 36 years old.
  Fact 0.1137: Ross, Mr. John Hugo is from Winnipeg, Manitoba, Canada.
  Fact 0.1138: Ross, Mr. John Hugo boarded at Southampton.
  Fact 0.1139: Ross, Mr. John Hugo's destination is Winnipeg, Manitoba, Canada.
  Fact 0.1140: Rothschild, Mr. Martin was 46 years old.
  Fact 0.1141: Rothschild, Mr. Martin is from New York City.
  Fact 0.1142: Rothschild, Mr. Martin boarded at Cherbourg.
  Fact 0.1143: Rothschild, Mr. Martin's destination is New York City.
  Fact 0.1144: Rothschild, Mrs. Elizabeth Jane Anne (née Barrett) was 54 years old.
  Fact 0.1145: Rothschild, Mrs. Elizabeth Jane Anne (née Barrett) is from New York City.
  Fact 0.1146: Rothschild, Mrs. Elizabeth Jane Anne (née Barrett) boarded at Cherbourg.
  Fact 0.1147: Rothschild, Mrs. Elizabeth Jane Anne (née Barrett)'s destination is New York City.
  Fact 0.1148: Rothschild, Mrs. Elizabeth Jane Anne (née Barrett) has 6 in the lifeboat or body column.
  Fact 0.1149: Rowe, Mr. Alfred G. was 59 years old.
  Fact 0.1150: Rowe, Mr. Alfred G. is from Liverpool, Merseyside, England, UK.
  Fact 0.1151: Rowe, Mr. Alfred G. boarded at Southampton.
  Fact 0.1152: Rowe, Mr. Alfred G.'s destination is New York City.
  Fact 0.1153: Rowe, Mr. Alfred G. has 109 in the lifeboat or body column.
  Fact 0.1154: Ryerson, Mr. Arthur Larned was 61 years old.
  Fact 0.1155: Ryerson, Mr. Arthur Larned is from Cooperstown, New York, US.
  Fact 0.1156: Ryerson, Mr. Arthur Larned boarded at Cherbourg.
  Fact 0.1157: Ryerson, Mr. Arthur Larned's destination is Cooperstown, New York, US.
  Fact 0.1158: Ryerson, Mrs. Emily Maria (née Borie) was 48 years old.
  Fact 0.1159: Ryerson, Mrs. Emily Maria (née Borie) is from Cooperstown, New York, US.
  Fact 0.1160: Ryerson, Mrs. Emily Maria (née Borie) boarded at Cherbourg.
  Fact 0.1161: Ryerson, Mrs. Emily Maria (née Borie)'s destination is Cooperstown, New York, US.
  Fact 0.1162: Miss Victorine Chaudanson was 36 years old.
  Fact 0.1163: Miss Victorine Chaudanson is listed as the maid.
  Fact 0.1164: Miss Victorine Chaudanson is from Cooperstown, New York, US.
  Fact 0.1165: Miss Victorine Chaudanson boarded at Cherbourg.
  Fact 0.1166: Miss Victorine Chaudanson's destination is Cooperstown, New York, US.
  Fact 0.1167: Ryerson, Miss Susan Parker "Suzette" was 21 years old.
  Fact 0.1168: Ryerson, Miss Susan Parker "Suzette" is from Cooperstown, New York, US.
  Fact 0.1169: Ryerson, Miss Susan Parker "Suzette" boarded at Cherbourg.
  Fact 0.1170: Ryerson, Miss Susan Parker "Suzette"'s destination is Cooperstown, New York, US.
  Fact 0.1171: Ryerson, Miss Emily Borie was 18 years old.
  Fact 0.1172: Ryerson, Miss Emily Borie is from Cooperstown, New York, US.
  Fact 0.1173: Ryerson, Miss Emily Borie boarded at Cherbourg.
  Fact 0.1174: Ryerson, Miss Emily Borie's destination is Cooperstown, New York, US.
  Fact 0.1175: Ryerson, Master John Borie "Jack" was 13 years old.
  Fact 0.1176: Ryerson, Master John Borie "Jack" is from Cooperstown, New York, US.
  Fact 0.1177: Ryerson, Master John Borie "Jack" boarded at Cherbourg.
  Fact 0.1178: Ryerson, Master John Borie "Jack"'s destination is Cooperstown, New York, US.
  Fact 0.1179: Miss Grace Scott Bowen was 45 years old.
  Fact 0.1180: Miss Grace Scott Bowen is listed as the governess.
  Fact 0.1181: Miss Grace Scott Bowen is from Cooperstown, New York, US.
  Fact 0.1182: Miss Grace Scott Bowen boarded at Cherbourg.
  Fact 0.1183: Miss Grace Scott Bowen's destination is Cooperstown, New York, US.
  Fact 0.1184: Saalfeld, Mr. Adolphe was 47 years old.
  Fact 0.1185: Saalfeld, Mr. Adolphe is from Manchester, England, UK.
  Fact 0.1186: Saalfeld, Mr. Adolphe boarded at Southampton.
  Fact 0.1187: Saalfeld, Mr. Adolphe's destination is New York City.
  Fact 0.1188: Salomon, Mr. Abraham Lincoln was 43 years old.
  Fact 0.1189: Salomon, Mr. Abraham Lincoln is from New York City.
  Fact 0.1190: Salomon, Mr. Abraham Lincoln boarded at Cherbourg.
  Fact 0.1191: Salomon, Mr. Abraham Lincoln's destination is New York City.
  Fact 0.1192: Schabert, Mrs. Emma (née Mock) was 35 years old.
  Fact 0.1193: Schabert, Mrs. Emma (née Mock) is from Hamburg, German Empire.
  Fact 0.1194: Schabert, Mrs. Emma (née Mock) boarded at Southampton.
  Fact 0.1195: Schabert, Mrs. Emma (née Mock)'s destination is New York City.
  Fact 0.1196: Schabert, Mrs. Emma (née Mock) has 11 in the lifeboat or body column.
  Fact 0.1197: Seward, Mr. Frederic Kimber was 34 years old.
  Fact 0.1198: Seward, Mr. Frederic Kimber is from New York City.
  Fact 0.1199: Seward, Mr. Frederic Kimber boarded at Southampton.
  Fact 0.1200: Seward, Mr. Frederic Kimber's destination is New York City.
  Fact 0.1201: Seward, Mr. Frederic Kimber has 7 in the lifeboat or body column.
  Fact 0.1202: Silverthorne, Mr. Spencer Victor was 35 years old.
  Fact 0.1203: Silverthorne, Mr. Spencer Victor is from St. Louis, Missouri, US.
  Fact 0.1204: Silverthorne, Mr. Spencer Victor boarded at Southampton.
  Fact 0.1205: Silverthorne, Mr. Spencer Victor's destination is St. Louis, Missouri, US.
  Fact 0.1206: Silverthorne, Mr. Spencer Victor has 5 in the lifeboat or body column.
  Fact 0.1207: Silvey, Mr. William Baird was 50 years old.
  Fact 0.1208: Silvey, Mr. William Baird is from Duluth, Minnesota, US.
  Fact 0.1209: Silvey, Mr. William Baird boarded at Cherbourg.
  Fact 0.1210: Silvey, Mr. William Baird's destination is Duluth, Minnesota, US.
  Fact 0.1211: Silvey, Mrs. Alice (née Munger) was 39 years old.
  Fact 0.1212: Silvey, Mrs. Alice (née Munger) is from Duluth, Minnesota, US.
  Fact 0.1213: Silvey, Mrs. Alice (née Munger) boarded at Cherbourg.
  Fact 0.1214: Silvey, Mrs. Alice (née Munger)'s destination is Duluth, Minnesota, US.
  Fact 0.1215: Silvey, Mrs. Alice (née Munger) has 11 in the lifeboat or body column.
  Fact 0.1216: Simonius-Blumer, Colonel Alfons was 56 years old.
  Fact 0.1217: Simonius-Blumer, Colonel Alfons is from Basel, Switzerland.
  Fact 0.1218: Simonius-Blumer, Colonel Alfons boarded at Southampton.
  Fact 0.1219: Simonius-Blumer, Colonel Alfons's destination is New York City.
  Fact 0.1220: Sloper, Mr. William Thompson was 28 years old.
  Fact 0.1221: Sloper, Mr. William Thompson is from New Britain, Connecticut, US.
  Fact 0.1222: Sloper, Mr. William Thompson boarded at Southampton.
  Fact 0.1223: Sloper, Mr. William Thompson's destination is New Britain, Connecticut, US.
  Fact 0.1224: Sloper, Mr. William Thompson has 7 in the lifeboat or body column.
  Fact 0.1225: Smart, Mr. John Montgomery was 56 years old.
  Fact 0.1226: Smart, Mr. John Montgomery is from Kildale, North Yorkshire, England, UK.
  Fact 0.1227: Smart, Mr. John Montgomery boarded at Southampton.
  Fact 0.1228: Smart, Mr. John Montgomery's destination is New York City.
  Fact 0.1229: Smith, Mr. James Clinch was 56 years old.
  Fact 0.1230: Smith, Mr. James Clinch is from Paris, France.
  Fact 0.1231: Smith, Mr. James Clinch boarded at Cherbourg.
  Fact 0.1232: Smith, Mr. James Clinch's destination is Long Island, New York, US.
  Fact 0.1233: Smith, Mr. Lucien Philip was 24 years old.
  Fact 0.1234: Smith, Mr. Lucien Philip is from Huntington, West Virginia, US.
  Fact 0.1235: Smith, Mr. Lucien Philip boarded at Cherbourg.
  Fact 0.1236: Smith, Mr. Lucien Philip's destination is Huntington, West Virginia, US.
  Fact 0.1237: Smith, Mrs. Mary Eloise (née Hughes) was 18 years old.
  Fact 0.1238: Smith, Mrs. Mary Eloise (née Hughes) is from Huntington, West Virginia, US.
  Fact 0.1239: Smith, Mrs. Mary Eloise (née Hughes) boarded at Cherbourg.
  Fact 0.1240: Smith, Mrs. Mary Eloise (née Hughes)'s destination is Huntington, West Virginia, US.
  Fact 0.1241: Smith, Mrs. Mary Eloise (née Hughes) has 6 in the lifeboat or body column.
  Fact 0.1242: Smith, Mr. Richard William was 57 years old.
  Fact 0.1243: Smith, Mr. Richard William is from Streatham, London, England, UK.
  Fact 0.1244: Smith, Mr. Richard William boarded at Southampton.
  Fact 0.1245: Smith, Mr. Richard William's destination is New York City.
  Fact 0.1246: Snyder, Mr. John Pillsbury was 24 years old.
  Fact 0.1247: Snyder, Mr. John Pillsbury is from Minneapolis, Minnesota, US.
  Fact 0.1248: Snyder, Mr. John Pillsbury boarded at Southampton.
  Fact 0.1249: Snyder, Mr. John Pillsbury's destination is Minneapolis, Minnesota, US.
  Fact 0.1250: Snyder, Mr. John Pillsbury has 7 in the lifeboat or body column.
  Fact 0.1251: Snyder, Mrs. Nellie (née Stevenson) was 23 years old.
  Fact 0.1252: Snyder, Mrs. Nellie (née Stevenson) is from Minneapolis, Minnesota, US.
  Fact 0.1253: Snyder, Mrs. Nellie (née Stevenson) boarded at Southampton.
  Fact 0.1254: Snyder, Mrs. Nellie (née Stevenson)'s destination is Minneapolis, Minnesota, US.
  Fact 0.1255: Snyder, Mrs. Nellie (née Stevenson) has 7 in the lifeboat or body column.
  Fact 0.1256: Spedden, Mr. Frederic Oakley was 45 years old.
  Fact 0.1257: Spedden, Mr. Frederic Oakley is from Tuxedo Park, New York, US.
  Fact 0.1258: Spedden, Mr. Frederic Oakley boarded at Cherbourg.
  Fact 0.1259: Spedden, Mr. Frederic Oakley's destination is Tuxedo Park, New York, US.
  Fact 0.1260: Spedden, Mrs. Margaretta Corning (née Stone) was 39 years old.
  Fact 0.1261: Spedden, Mrs. Margaretta Corning (née Stone) is from Tuxedo Park, New York, US.
  Fact 0.1262: Spedden, Mrs. Margaretta Corning (née Stone) boarded at Cherbourg.
  Fact 0.1263: Spedden, Mrs. Margaretta Corning (née Stone)'s destination is Tuxedo Park, New York, US.
  Fact 0.1264: Miss Helen Alice Wilson was 31 years old.
  Fact 0.1265: Miss Helen Alice Wilson is listed as the maid.
  Fact 0.1266: Miss Helen Alice Wilson is from Tuxedo Park, New York, US.
  Fact 0.1267: Miss Helen Alice Wilson boarded at Cherbourg.
  Fact 0.1268: Miss Helen Alice Wilson's destination is Tuxedo Park, New York, US.
  Fact 0.1269: Spedden, Master Robert Douglas was 6 years old.
  Fact 0.1270: Spedden, Master Robert Douglas is from Tuxedo Park, New York, US.
  Fact 0.1271: Spedden, Master Robert Douglas boarded at Cherbourg.
  Fact 0.1272: Spedden, Master Robert Douglas's destination is Tuxedo Park, New York, US.
  Fact 0.1273: Miss Elizabeth Margaret Burns was 41 years old.
  Fact 0.1274: Miss Elizabeth Margaret Burns is listed as the nurse.
  Fact 0.1275: Miss Elizabeth Margaret Burns is from Tuxedo Park, New York, US.
  Fact 0.1276: Miss Elizabeth Margaret Burns boarded at Cherbourg.
  Fact 0.1277: Miss Elizabeth Margaret Burns's destination is Tuxedo Park, New York, US.
  Fact 0.1278: Spencer, Mr. William Augustus was 57 years old.
  Fact 0.1279: Spencer, Mr. William Augustus is from New York City.
  Fact 0.1280: Spencer, Mr. William Augustus boarded at Cherbourg.
  Fact 0.1281: Spencer, Mr. William Augustus's destination is New York City.
  Fact 0.1282: Spencer, Mrs. Marie Eugénie (née Demougeot) was 45 years old.
  Fact 0.1283: Spencer, Mrs. Marie Eugénie (née Demougeot) is from New York City.
  Fact 0.1284: Spencer, Mrs. Marie Eugénie (née Demougeot) boarded at Cherbourg.
  Fact 0.1285: Spencer, Mrs. Marie Eugénie (née Demougeot)'s destination is New York City.
  Fact 0.1286: Spencer, Mrs. Marie Eugénie (née Demougeot) has 6 in the lifeboat or body column.
  Fact 0.1287: Miss Eugenie Elise Lurette was 59 years old.
  Fact 0.1288: Miss Eugenie Elise Lurette is listed as the maid.
  Fact 0.1289: Miss Eugenie Elise Lurette is from New York City.
  Fact 0.1290: Miss Eugenie Elise Lurette boarded at Cherbourg.
  Fact 0.1291: Miss Eugenie Elise Lurette's destination is New York City.
  Fact 0.1292: Miss Eugenie Elise Lurette has 6 in the lifeboat or body column.
  Fact 0.1293: Stähelin-Maeglin, Dr. Max was 32 years old.
  Fact 0.1294: Stähelin-Maeglin, Dr. Max is from Basel, Switzerland.
  Fact 0.1295: Stähelin-Maeglin, Dr. Max boarded at Southampton.
  Fact 0.1296: Stähelin-Maeglin, Dr. Max's destination is New York City.
  Fact 0.1297: Stead, Mr. William Thomas was 62 years old.
  Fact 0.1298: Stead, Mr. William Thomas is from London, England, UK.
  Fact 0.1299: Stead, Mr. William Thomas boarded at Southampton.
  Fact 0.1300: Stead, Mr. William Thomas's destination is New York City.
  Fact 0.1301: Stengel, Mr. Charles Emil Henry was 54 years old.
  Fact 0.1302: Stengel, Mr. Charles Emil Henry is from Newark, New Jersey, US.
  Fact 0.1303: Stengel, Mr. Charles Emil Henry boarded at Cherbourg.
  Fact 0.1304: Stengel, Mr. Charles Emil Henry's destination is Newark, New Jersey, US.
  Fact 0.1305: Stengel, Mrs. Annie May (née Morris) was 44 years old.
  Fact 0.1306: Stengel, Mrs. Annie May (née Morris) is from Newark, New Jersey, US.
  Fact 0.1307: Stengel, Mrs. Annie May (née Morris) boarded at Cherbourg.
  Fact 0.1308: Stengel, Mrs. Annie May (née Morris)'s destination is Newark, New Jersey, US.
  Fact 0.1309: Stengel, Mrs. Annie May (née Morris) has 5 in the lifeboat or body column.
  Fact 0.1310: Stephenson, Mrs. Martha (née Eustis) was 52 years old.
  Fact 0.1311: Stephenson, Mrs. Martha (née Eustis) is from Paris, France.
  Fact 0.1312: Stephenson, Mrs. Martha (née Eustis) boarded at Cherbourg.
  Fact 0.1313: Stephenson, Mrs. Martha (née Eustis)'s destination is Haverford, Pennsylvania, US.
  Fact 0.1314: Stewart, Mr. Albert A. was 54 years old.
  Fact 0.1315: Stewart, Mr. Albert A. is from Cincinnati, Ohio, US.
  Fact 0.1316: Stewart, Mr. Albert A. boarded at Cherbourg.
  Fact 0.1317: Stewart, Mr. Albert A.'s destination is Gallipolis, Ohio, US.
  Fact 0.1318: Stone, Mrs. Martha Evelyn (née Stevens) was 62 years old.
  Fact 0.1319: Stone, Mrs. Martha Evelyn (née Stevens) is from New York City.
  Fact 0.1320: Stone, Mrs. Martha Evelyn (née Stevens) boarded at Southampton.
  Fact 0.1321: Stone, Mrs. Martha Evelyn (née Stevens)'s destination is New York City.
  Fact 0.1322: Stone, Mrs. Martha Evelyn (née Stevens) has 6 in the lifeboat or body column.
  Fact 0.1323: Miss Amelie "Amelia" Icard was 38 years old.
  Fact 0.1324: Miss Amelie "Amelia" Icard is listed as the maid.
  Fact 0.1325: Miss Amelie "Amelia" Icard is from New York City.
  Fact 0.1326: Miss Amelie "Amelia" Icard boarded at Southampton.
  Fact 0.1327: Miss Amelie "Amelia" Icard's destination is New York City.
  Fact 0.1328: Miss Amelie "Amelia" Icard has 6 in the lifeboat or body column.
  Fact 0.1329: Straus, Mr. Isidor was 67 years old.
  Fact 0.1330: Straus, Mr. Isidor is from New York City.
  Fact 0.1331: Straus, Mr. Isidor boarded at Southampton.
  Fact 0.1332: Straus, Mr. Isidor's destination is New York City.
  Fact 0.1333: Straus, Mr. Isidor has 96 in the lifeboat or body column.
  Fact 0.1334: Mr. John Farthing was 57 years old.
  Fact 0.1335: Mr. John Farthing is listed as the valet.
  Fact 0.1336: Mr. John Farthing is from New York City.
  Fact 0.1337: Mr. John Farthing boarded at Southampton.
  Fact 0.1338: Mr. John Farthing's destination is New York City.
  Fact 0.1339: Straus, Mrs. Rosalie Ida (née Blun) was 63 years old.
  Fact 0.1340: Straus, Mrs. Rosalie Ida (née Blun) is from New York City.
  Fact 0.1341: Straus, Mrs. Rosalie Ida (née Blun) boarded at Southampton.
  Fact 0.1342: Straus, Mrs. Rosalie Ida (née Blun)'s destination is New York City.
  Fact 0.1343: Miss Ellen Bird was 31 years old.
  Fact 0.1344: Miss Ellen Bird is listed as the maid.
  Fact 0.1345: Miss Ellen Bird is from New York City.
  Fact 0.1346: Miss Ellen Bird boarded at Southampton.
  Fact 0.1347: Miss Ellen Bird's destination is New York City.
  Fact 0.1348: Miss Ellen Bird has 8 in the lifeboat or body column.
  Fact 0.1349: Sutton, Mr. Frederick was 61 years old.
  Fact 0.1350: Sutton, Mr. Frederick is from Haddonfield, New Jersey, US.
  Fact 0.1351: Sutton, Mr. Frederick boarded at Southampton.
  Fact 0.1352: Sutton, Mr. Frederick's destination is Haddonfield, New Jersey, US.
  Fact 0.1353: Sutton, Mr. Frederick has 46 in the lifeboat or body column.
  Fact 0.1354: Swift, Mrs. Margaret Welles (née Barron) was 46 years old.
  Fact 0.1355: Swift, Mrs. Margaret Welles (née Barron) is from New York City.
  Fact 0.1356: Swift, Mrs. Margaret Welles (née Barron) boarded at Southampton.
  Fact 0.1357: Swift, Mrs. Margaret Welles (née Barron)'s destination is New York City.
  Fact 0.1358: Swift, Mrs. Margaret Welles (née Barron) has 8 in the lifeboat or body column.
  Fact 0.1359: Taussig, Mr. Emil was 52 years old.
  Fact 0.1360: Taussig, Mr. Emil is from New York City.
  Fact 0.1361: Taussig, Mr. Emil boarded at Southampton.
  Fact 0.1362: Taussig, Mr. Emil's destination is New York City.
  Fact 0.1363: Taussig, Mrs. Tillie (née Mandelbaum) was 39 years old.
  Fact 0.1364: Taussig, Mrs. Tillie (née Mandelbaum) is from New York City.
  Fact 0.1365: Taussig, Mrs. Tillie (née Mandelbaum) boarded at Southampton.
  Fact 0.1366: Taussig, Mrs. Tillie (née Mandelbaum)'s destination is New York City.
  Fact 0.1367: Taussig, Mrs. Tillie (née Mandelbaum) has 8 in the lifeboat or body column.
  Fact 0.1368: Taussig, Miss Ruth was 18 years old.
  Fact 0.1369: Taussig, Miss Ruth is from New York City.
  Fact 0.1370: Taussig, Miss Ruth boarded at Southampton.
  Fact 0.1371: Taussig, Miss Ruth's destination is New York City.
  Fact 0.1372: Taussig, Miss Ruth has 8 in the lifeboat or body column.
  Fact 0.1373: Taylor, Mr. Elmer Zebley was 48 years old.
  Fact 0.1374: Taylor, Mr. Elmer Zebley is from London, England, UK.
  Fact 0.1375: Taylor, Mr. Elmer Zebley boarded at Southampton.
  Fact 0.1376: Taylor, Mr. Elmer Zebley's destination is East Orange, New Jersey, US.
  Fact 0.1377: Taylor, Mr. Elmer Zebley has 5 in the lifeboat or body column.
  Fact 0.1378: Taylor, Mrs. Juliet Cummins (née Wright) was 48 years old.
  Fact 0.1379: Taylor, Mrs. Juliet Cummins (née Wright) is from London, England, UK.
  Fact 0.1380: Taylor, Mrs. Juliet Cummins (née Wright) boarded at Southampton.
  Fact 0.1381: Taylor, Mrs. Juliet Cummins (née Wright)'s destination is East Orange, New Jersey, US.
  Fact 0.1382: Taylor, Mrs. Juliet Cummins (née Wright) has 5 in the lifeboat or body column.
  Fact 0.1383: Thayer, Mr. John Borland II was 49 years old.
  Fact 0.1384: Thayer, Mr. John Borland II is from Haverford, Pennsylvania, US.
  Fact 0.1385: Thayer, Mr. John Borland II boarded at Cherbourg.
  Fact 0.1386: Thayer, Mr. John Borland II's destination is Haverford, Pennsylvania, US.
  Fact 0.1387: Thayer, Mrs. Marian Longsteth (née Morris) was 39 years old.
  Fact 0.1388: Thayer, Mrs. Marian Longsteth (née Morris) is from Haverford, Pennsylvania, US.
  Fact 0.1389: Thayer, Mrs. Marian Longsteth (née Morris) boarded at Cherbourg.
  Fact 0.1390: Thayer, Mrs. Marian Longsteth (née Morris)'s destination is Haverford, Pennsylvania, US.
  Fact 0.1391: Miss Margaret Fleming was 42 years old.
  Fact 0.1392: Miss Margaret Fleming is listed as the maid.
  Fact 0.1393: Miss Margaret Fleming is from Haverford, Pennsylvania, US.
  Fact 0.1394: Miss Margaret Fleming boarded at Cherbourg.
  Fact 0.1395: Miss Margaret Fleming's destination is Haverford, Pennsylvania, US.
  Fact 0.1396: Thayer, Mr. John Borland "Jack" III was 17 years old.
  Fact 0.1397: Thayer, Mr. John Borland "Jack" III is from Haverford, Pennsylvania, US.
  Fact 0.1398: Thayer, Mr. John Borland "Jack" III boarded at Cherbourg.
  Fact 0.1399: Thayer, Mr. John Borland "Jack" III's destination is Haverford, Pennsylvania, US.
  Fact 0.1400: Thorne, Mrs. Gertrude Maybelle (née McMinn) was 37 years old.
  Fact 0.1401: Thorne, Mrs. Gertrude Maybelle (née McMinn) is from New York City, New York, US.
  Fact 0.1402: Thorne, Mrs. Gertrude Maybelle (née McMinn) boarded at Cherbourg.
  Fact 0.1403: Thorne, Mrs. Gertrude Maybelle (née McMinn)'s destination is New York City, New York, US.
  Fact 0.1404: Tucker, Mr. Gilbert Milligan Jr. was 31 years old.
  Fact 0.1405: Tucker, Mr. Gilbert Milligan Jr. is from Albany, New York, US.
  Fact 0.1406: Tucker, Mr. Gilbert Milligan Jr. boarded at Cherbourg.
  Fact 0.1407: Tucker, Mr. Gilbert Milligan Jr.'s destination is Albany, New York, US.
  Fact 0.1408: Tucker, Mr. Gilbert Milligan Jr. has 7 in the lifeboat or body column.
  Fact 0.1409: Uruchurtu, Don Manuel E. was 40 years old.
  Fact 0.1410: Uruchurtu, Don Manuel E. is from Mexico City, Mexico.
  Fact 0.1411: Uruchurtu, Don Manuel E. boarded at Cherbourg.
  Fact 0.1412: Uruchurtu, Don Manuel E.'s destination is Mexico City, Mexico.
  Fact 0.1413: Van der Hoef, Mr. Wyckoff was 61 years old.
  Fact 0.1414: Van der Hoef, Mr. Wyckoff is from Brooklyn, New York, US.
  Fact 0.1415: Van der Hoef, Mr. Wyckoff boarded at Belfast.
  Fact 0.1416: Van der Hoef, Mr. Wyckoff's destination is Brooklyn, New York, US.
  Fact 0.1417: Van der Hoef, Mr. Wyckoff has 245 in the lifeboat or body column.
  Fact 0.1418: Walker, Mr. William Anderson was 48 years old.
  Fact 0.1419: Walker, Mr. William Anderson is from East Orange, New Jersey, US.
  Fact 0.1420: Walker, Mr. William Anderson boarded at Southampton.
  Fact 0.1421: Walker, Mr. William Anderson's destination is East Orange, New Jersey, US.
  Fact 0.1422: Warren, Mr. Frank Manley was 63 years old.
  Fact 0.1423: Warren, Mr. Frank Manley is from Portland, Oregon, US.
  Fact 0.1424: Warren, Mr. Frank Manley boarded at Cherbourg.
  Fact 0.1425: Warren, Mr. Frank Manley's destination is Portland, Oregon, US.
  Fact 0.1426: Warren, Mrs. Anna Sophia (née Atkinson) was 60 years old.
  Fact 0.1427: Warren, Mrs. Anna Sophia (née Atkinson) is from Portland, Oregon, US.
  Fact 0.1428: Warren, Mrs. Anna Sophia (née Atkinson) boarded at Cherbourg.
  Fact 0.1429: Warren, Mrs. Anna Sophia (née Atkinson)'s destination is Portland, Oregon, US.
  Fact 0.1430: Warren, Mrs. Anna Sophia (née Atkinson) has 5 in the lifeboat or body column.
  Fact 0.1431: Weir, Colonel John was 59 years old.
  Fact 0.1432: Weir, Colonel John is from New York City.
  Fact 0.1433: Weir, Colonel John boarded at Southampton.
  Fact 0.1434: Weir, Colonel John's destination is New York City.
  Fact 0.1435: White, Mr. Percival Wayland was 54 years old.
  Fact 0.1436: White, Mr. Percival Wayland is from Brunswick, Maine, US.
  Fact 0.1437: White, Mr. Percival Wayland boarded at Southampton.
  Fact 0.1438: White, Mr. Percival Wayland's destination is Brunswick, Maine, US.
  Fact 0.1439: White, Mr. Richard Frasar was 21 years old.
  Fact 0.1440: White, Mr. Richard Frasar is from Brunswick, Maine, US.
  Fact 0.1441: White, Mr. Richard Frasar boarded at Southampton.
  Fact 0.1442: White, Mr. Richard Frasar's destination is Brunswick, Maine, US.
  Fact 0.1443: White, Mr. Richard Frasar has 169 in the lifeboat or body column.
  Fact 0.1444: White, Mrs. Ella (née Holmes) was 55 years old.
  Fact 0.1445: White, Mrs. Ella (née Holmes) is from New York City.
  Fact 0.1446: White, Mrs. Ella (née Holmes) boarded at Cherbourg.
  Fact 0.1447: White, Mrs. Ella (née Holmes)'s destination is New York City.
  Fact 0.1448: White, Mrs. Ella (née Holmes) has 8 in the lifeboat or body column.
  Fact 0.1449: Miss Amelia Mayo "Nellie" Bessette was 39 years old.
  Fact 0.1450: Miss Amelia Mayo "Nellie" Bessette is listed as the maid.
  Fact 0.1451: Miss Amelia Mayo "Nellie" Bessette is from New York City.
  Fact 0.1452: Miss Amelia Mayo "Nellie" Bessette boarded at Cherbourg.
  Fact 0.1453: Miss Amelia Mayo "Nellie" Bessette's destination is New York City.
  Fact 0.1454: Miss Amelia Mayo "Nellie" Bessette has 8 in the lifeboat or body column.
  Fact 0.1455: Mr. Sante Righini was 22 years old.
  Fact 0.1456: Mr. Sante Righini is listed as the manservant.
  Fact 0.1457: Mr. Sante Righini is from New York City.
  Fact 0.1458: Mr. Sante Righini boarded at Cherbourg.
  Fact 0.1459: Mr. Sante Righini's destination is New York City.
  Fact 0.1460: Mr. Sante Righini has 232 in the lifeboat or body column.
  Fact 0.1461: Wick, Colonel George Dennick was 58 years old.
  Fact 0.1462: Wick, Colonel George Dennick is from Youngstown, Ohio, US.
  Fact 0.1463: Wick, Colonel George Dennick boarded at Southampton.
  Fact 0.1464: Wick, Colonel George Dennick's destination is Youngstown, Ohio, US.
  Fact 0.1465: Wick, Colonel George Dennick has 8 in the lifeboat or body column.
  Fact 0.1466: Wick, Mrs. Mary (née Hitchcock) was 45 years old.
  Fact 0.1467: Wick, Mrs. Mary (née Hitchcock) is from Youngstown, Ohio, US.
  Fact 0.1468: Wick, Mrs. Mary (née Hitchcock) boarded at Southampton.
  Fact 0.1469: Wick, Mrs. Mary (née Hitchcock)'s destination is Youngstown, Ohio, US.
  Fact 0.1470: Wick, Mrs. Mary (née Hitchcock) has 8 in the lifeboat or body column.
  Fact 0.1471: Wick, Miss Mary Natalie was 31 years old.
  Fact 0.1472: Wick, Miss Mary Natalie is from Youngstown, Ohio, US.
  Fact 0.1473: Wick, Miss Mary Natalie boarded at Southampton.
  Fact 0.1474: Wick, Miss Mary Natalie's destination is Youngstown, Ohio, US.
  Fact 0.1475: Wick, Miss Mary Natalie has 8 in the lifeboat or body column.
  Fact 0.1476: Widener, Mr. George Dunton was 50 years old.
  Fact 0.1477: Widener, Mr. George Dunton is from Philadelphia, Pennsylvania, US.
  Fact 0.1478: Widener, Mr. George Dunton boarded at Southampton.
  Fact 0.1479: Widener, Mr. George Dunton's destination is Philadelphia, Pennsylvania, US.
  Fact 0.1480: Mr. Edwin Herbert Keeping was 33 years old.
  Fact 0.1481: Mr. Edwin Herbert Keeping is listed as the valet.
  Fact 0.1482: Mr. Edwin Herbert Keeping is from Philadelphia, Pennsylvania, US.
  Fact 0.1483: Mr. Edwin Herbert Keeping boarded at Southampton.
  Fact 0.1484: Mr. Edwin Herbert Keeping's destination is Philadelphia, Pennsylvania, US.
  Fact 0.1485: Mr. Edwin Herbert Keeping has 45 in the lifeboat or body column.
  Fact 0.1486: Widener, Mrs. Eleanor (née Elkins) was 50 years old.
  Fact 0.1487: Widener, Mrs. Eleanor (née Elkins) is from Philadelphia, Pennsylvania, US.
  Fact 0.1488: Widener, Mrs. Eleanor (née Elkins) boarded at Southampton.
  Fact 0.1489: Widener, Mrs. Eleanor (née Elkins)'s destination is Philadelphia, Pennsylvania, US.
  Fact 0.1490: Miss Amalie Henriette "Emily" Gieger was 35 years old.
  Fact 0.1491: Miss Amalie Henriette "Emily" Gieger is listed as the maid.
  Fact 0.1492: Miss Amalie Henriette "Emily" Gieger is from Philadelphia, Pennsylvania, US.
  Fact 0.1493: Miss Amalie Henriette "Emily" Gieger boarded at Southampton.
  Fact 0.1494: Miss Amalie Henriette "Emily" Gieger's destination is Philadelphia, Pennsylvania, US.
  Fact 0.1495: Widener, Mr. Harry Elkins was 27 years old.
  Fact 0.1496: Widener, Mr. Harry Elkins is from Philadelphia, Pennsylvania, US.
  Fact 0.1497: Widener, Mr. Harry Elkins boarded at Southampton.
  Fact 0.1498: Widener, Mr. Harry Elkins's destination is Philadelphia, Pennsylvania, US.
  Fact 0.1499: Willard, Miss Constance was 21 years old.
  Fact 0.1500: Willard, Miss Constance is from Duluth, Minnesota, US.
  Fact 0.1501: Willard, Miss Constance boarded at Southampton.
  Fact 0.1502: Willard, Miss Constance's destination is Duluth, Minnesota, US.
  Fact 0.1503: Willard, Miss Constance has 8 in the lifeboat or body column.
  Fact 0.1504: Williams, Mr. Charles Duane was 51 years old.
  Fact 0.1505: Williams, Mr. Charles Duane is from Geneva, Switzerland.
  Fact 0.1506: Williams, Mr. Charles Duane boarded at Cherbourg.
  Fact 0.1507: Williams, Mr. Charles Duane's destination is Radnor, Pennsylvania, US.
  Fact 0.1508: Williams, Mr. Richard Norris II was 21 years old.
  Fact 0.1509: Williams, Mr. Richard Norris II is from Geneva, Switzerland.
  Fact 0.1510: Williams, Mr. Richard Norris II boarded at Cherbourg.
  Fact 0.1511: Williams, Mr. Richard Norris II's destination is Radnor, Pennsylvania, US.
  Fact 0.1512: Woolner, Mr. Hugh was 45 years old.
  Fact 0.1513: Woolner, Mr. Hugh is from London, England, UK.
  Fact 0.1514: Woolner, Mr. Hugh boarded at Southampton.
  Fact 0.1515: Woolner, Mr. Hugh's destination is New York City.
  Fact 0.1516: Wright, Mr. George was 62 years old.
  Fact 0.1517: Wright, Mr. George is from Halifax, Nova Scotia, Canada.
  Fact 0.1518: Wright, Mr. George boarded at Southampton.
  Fact 0.1519: Wright, Mr. George's destination is Halifax, Nova Scotia, Canada.
  Fact 0.1520: Young, Miss Marie Grice was 36 years old.
  Fact 0.1521: Young, Miss Marie Grice is from New York City.
  Fact 0.1522: Young, Miss Marie Grice boarded at Cherbourg.
  Fact 0.1523: Young, Miss Marie Grice's destination is New York City.
  Fact 0.1524: Young, Miss Marie Grice has 8 in the lifeboat or body column.

Retrieved items:
<item 1>
Passengers of the RMS Titanic
Among others were industrialist magnate and millionaire Benjamin Guggenheim ; Macy 's department store owner and former member of the United States House of
Representatives , Isidor Straus and his wife Ida ; George Dennick Wick , founder and president of Youngstown Sheet and Tube Company ; millionaire streetcar
magnate George Dunton Widener ; vice president of Pennsylvania Railroad , John Thayer and his wife Marian ; Charles Hays , president of Canada 's Grand Trunk
Railway ; William Ernest Carter and his wife , American social elite Lucile Carter ; millionaire , philanthropist and women 's rights activist Margaret Brown ;
tennis star and banker Karl Behr ; famous American silent film actress Dorothy Gibson ; prominent Buffalo architect Edward Austin Kent ; and President William
Howard Taft 's military aide , Major Archibald Butt , who was returning to resume his duties after a six - week trip to Europe .
</item 1>

<item 2>
Passengers of the RMS Titanic
Titanic ( 1979 ) Titanic : The Complete Story ( 1994 ) Titanic ( 1996 ) No Greater Love ( 1996 ) `` A Flight to Remember '' ( Futurama ) ( 1999 ) Titanic ( 2012
) Titanic : Blood and Steel ( 2012 ) Saving the Titanic ( 2012 ) Music `` The Titanic ( It Was Sad When That Great Ship Went Down ) '' ( folk song ) The Sinking
of the Titanic ( music composition ) Titanic ( musical ) The Unsinkable Molly Brown ( musical ) `` My Heart Will Go On '' ( Celine Dion song ) `` Nearer , My
God , to Thee '' ( song ) Video games Titanic : Adventure Out of Time ( 1996 ) Titanic : Honor and Glory ( TBA ) Museums and exhibitions SeaCity Museum (
Southampton ) Titanic Museum ( Branson , Missouri ) Titanic Museum ( Pigeon Forge , Tennessee ) Maritime Museum of the Atlantic ( Halifax ) Titanic Belfast
Places Titanic ( Canada ) Titanic Canyon Titanic Quarter , Belfast Cape Race , Newfoundland Fairview Cemetery , Halifax , Nova Scotia Mount Olivet Cemetery (
Halifax ) Related Ships RMS Olympic RMS Carpathia HMHS Britannic CS Mackay - Bennett
</item 2>

<item 3>
Passengers of the RMS Titanic
W.W. Norton & Company . p. 85 . ISBN 0 - 393 - 04782 - 2 . Jump up ^ Charles Pellegrino Web -- Edith Russell Jump up ^ Butler , Daniel Allen ( 1998 ) .
Unsinkable The Full Story of the RMS Titanic . Stackpole Books . pp. 200 -- 202 . ISBN 978 - 0 - 8117 - 1814 - 1 . Jump up ^ `` Maritime Museum of the Atlantic
Titanic Research Page -- Victims '' . Museum.gov.ns.ca. 8 November 2010 . Archived from the original on 7 December 2009 . Retrieved 29 January 2011 . Jump up ^
Mowbray , Jay Henry ( 1912 ) . `` CHAPTER XXI . THE FUNERAL SHIP AND ITS DEAD '' . The sinking of the Titanic ( 1912 ) . Archived from the original on 11
October 2007 . Retrieved 24 November 2008 . Jump up ^ Encyclopedia Titanica . `` Titanic Victims buried at Fairview Lawn Cemetery '' .
</item 3>

<item 4>
Passengers of the RMS Titanic
Wikimedia Commons has media related to RMS Titanic . `` Georgians on the Titanic '' . UGA Law School . Archived from the original on 14 March 2012 . `` May
Futrelle Survived Titanic '' . UGA Law School . 1994 . Archived from the original on 14 March 2012 . `` Notable People '' . Titanic Archive . `` On the Titanic
: Archie Butt '' . UGA Law School . Archived from the original on 7 July 2011 . `` On the Titanic : Jacques Futrelle '' . UGA Law School . Archived from the
original on 14 March 2012 . `` RMS Titanic passenger and crew biographies '' . Encyclopedia Titanica . `` Titanic Passenger Postcard : Third Class '' . Shapell
Manuscript Foundation . RMS Titanic First class facilities Second and Third class facilities Grand Staircase Animals aboard Musicians Sinking Alternative
theories Changes in safety practices Legends and myths Lifeboats Lifeboat No.
</item 4>

<item 5>
Passengers of the RMS Titanic
In the book Titanic : Men and Children First ( October 1998 ) , Judith Geller stated that `` officially were 154 Syrians on board the Titanic and 29 were saved
: four men , five children and 20 women '' . Chinese passengers ( edit ) Eight passengers are listed on the passenger list with a home country of China , from
the hometown of Hong Kong , with a destination of New York . Six of these persons survived the disaster . They were not permitted to enter the United States due
to the Chinese Exclusion Act . Survivors and victims ( edit ) Main articles : Sinking of the RMS Titanic and Lifeboats of the RMS Titanic On the night of 14
April 1912 at around 11 : 40 pm , while the RMS Titanic was sailing about 400 miles ( 640 km ) south of the Grand Banks of Newfoundland , the ship struck an
iceberg and began to sink . Shortly before midnight , Captain Edward Smith ordered the ship 's lifeboats to be readied and a distress call was sent out .
</item 5>

<item 6>
Passengers of the RMS Titanic
Rev. John Harper , a well - known Baptist pastor from Scotland , was travelling to America with his daughter and niece in order to preach at the Moody Church in
Chicago . Schoolteacher Lawrence Beesley , a science master at Dulwich College , spent much of his time aboard the ship in the library . Two months after the
sinking , he wrote and published The Loss of the SS Titanic , the first eyewitness account of the disaster . The Laroche family , father Joseph and daughters
Simonne and Louise , were the only known passengers of black ancestry on board the ship . They , along with Joseph 's pregnant wife Juliette , were travelling
to Joseph 's native island of Haiti . Joseph hoped that a move from their former home in Paris back to Haiti , where his uncle Cincinnatus Leconte was president
, would take his family away from racial discrimination . Another French family travelling in second class was the Navratils , travelling under the assumed name
Hoffman . Michel Navratil , a Slovak - born French tailor , had kidnapped his two young sons , Michel Jr.
</item 6>

<item 7>
Passengers of the RMS Titanic
C. ) Butt - Millet Memorial Fountain ( Washington , D.C. ) Popular culture Books Futility , or the Wreck of the Titan ( 1898 ) A Night to Remember ( book )
Polar the Titanic Bear Films Saved from the Titanic ( 1912 ) In Nacht und Eis ( 1912 ) Atlantic ( 1929 ) Titanic ( 1943 ) Titanic ( 1953 ) A Night to Remember (
1958 ) The Unsinkable Molly Brown ( 1964 ) Raise the Titanic ( 1980 ) Secrets of the Titanic ( 1986 ) Titanica ( 1992 ) Titanic ( 1997 ) The Legend of the
Titanic ( 1999 ) Titanic : The Legend Goes On ( 2000 ) Ghosts of the Abyss ( 2003 ) Tentacolino ( 2004 ) Titanic II ( 2010 ) Television S.O.S.
</item 7>

<item 8>
Passengers of the RMS Titanic
Victims whose remains were recovered after the sinking are listed with a superscript next to the body number , indicating the recovery vessel : MB -- CS Mackay
- Bennett ( bodies 1 -- 306 ) M -- CS Minia ( bodies 307 -- 323 ) MM -- CGS Montmagny ( bodies 326 -- 329 ) A -- SS Algerine ( body 330 ) O -- RMS Oceanic (
bodies 331 -- 333 ) I -- SS Ilford ( body 334 ) OT -- SS Ottawa ( body 335 ) Numbers 324 and 325 were unused , and the six bodies buried at sea by the Carpathia
also went unnumbered . First class ( edit ) Name Age Hometown Boarded Destination Lifeboat Body Allen , Miss Elizabeth Walton 29 St. Louis , Missouri , US
Southampton St. Louis , Missouri , US Allison , Mr. Hudson Joshua Creighton 30 Montreal , Quebec , Canada Southampton Montreal , Quebec , Canada 135 and
chauffeur , Mr.
</item 8>

<item 9>
Passengers of the RMS Titanic
Jump up ^ Brewster , Hugh ; Coulter , Laurie ( 1998 ) . 882 1 / 2 Amazing Answers To Your Questions About The Titanic . Scholastic Paperbacks . p. 18 . ISBN 978
- 0 - 8117 - 1814 - 1 . Jump up ^ I Survived the Titanic : Ruth Becker Jump up ^ `` Whitaker Centre -- ' ' Titanic Artifact Exhibit : Ministry Through Tragedy '
' '' ( PDF ) . Archived from the original ( PDF ) on 4 July 2011 . Retrieved 6 July 2011 . Jump up ^ `` Fr Thomas Roussel Davids Byles '' . Encyclopedia
Titanica . Retrieved 15 July 2011 . Jump up ^ `` Pastor John Harper and the Titanic Story '' . Harper Memorial Baptist Church . Archived from the original on 17
April 2012 . Retrieved 2 April 2012 . Jump up ^ `` Lawrence Beesley -- Celebrated Titanic Survivor '' . Bygonederbyshire.co.uk . Retrieved 6 July 2011 .
</item 9>

<item 10>
Passengers of the RMS Titanic
Of the 711 passengers and crew rescued by the Carpathia , six , including first class passenger William F. Hoyt , either died in a lifeboat during the night or
on board the Carpathia the next morning , and were buried at sea . In the days following the sinking , several ships sailed to the disaster area to recover
victims ' bodies . The White Star Line chartered the cable ship Mackay - Bennett from Halifax , Nova Scotia to retrieve bodies . Three other ships followed in
the search : the cable ship Minia , the lighthouse supply ship Montmagny and the sealing vessel Algerine . Each ship left with embalming supplies , undertakers
, and clergy . Upon recovery , each body retrieved by the Mackay - Bennett was numbered and given as detailed a description as possible to help aid in
identification . The physical appearance of each body -- height , weight , age , hair and eye colour , visible birthmarks , scars or tattoos , was catalogued
and any personal effects on the bodies were gathered and placed in small canvas bags corresponding to their number .
</item 10>

<item 11>
Passengers of the RMS Titanic
Collapsible B floated away from the ship upside down , while Collapsible A became half - filled with water after the supports for its canvas sides were broken
in the fall from the roof of the officers ' quarters . There were arguments in some of the lifeboats about going back to pick up people in the water , but many
survivors were afraid of being swamped by people trying to climb into the lifeboat or being pulled down by the suction from the sinking Titanic , though it
turned out that there had been very little suction . At 2 : 20 am , Titanic herself sank . A small number of passengers and crew were able to make their way to
the two unlaunched collapsible boats , surviving for several hours ( some still clinging to the overturned Collapsible B) until they were rescued by Fifth
Officer Harold Lowe . The RMS Carpathia arriving at Pier 54 with Titanic survivors . At 4 : 10 am , the RMS Carpathia arrived at the site of the sinking and
began rescuing survivors . By 8 : 30 am , she picked up the last lifeboat with survivors and left the area at 08 : 50 bound for Pier 54 in New York City .
</item 11>

<item 12>
Passengers of the RMS Titanic
1 British inquiry US inquiry Wreck of Titanic Maritime Memorial Act Deck officers Edward J. Smith ( Captain ) Henry Tingle Wilde ( Chief Officer ) William
McMaster Murdoch ( First Officer ) Charles H. Lightoller ( Second Officer ) Herbert Pitman ( Third Officer ) Joseph G. Boxhall ( Fourth Officer ) Harold G. Lowe
( Fifth Officer ) James Paul Moody ( Sixth Officer ) Joseph Bell ( Machine Room Manager ) Crew members Frederick Barrett Harold Bride William Denton Cox Sid
Daniels Alfred Frank Evans Frederick Fleet Luigi Gatti Robert Hichens Violet Jessop Charles Joughin Reginald Lee Evelyn Marsden William Mintram Jack Phillips
George Symons Passengers Fatalities Allison family Thomas Andrews John Jacob Astor IV David John Bowen Archibald Butt Thomas Byles Walter Donald Douglas Edith
Corse Evans Annie Funk Jacques Futrelle Sidney Leslie Goodwin Benjamin Guggenheim John Harper Wallace Hartley Charles Melville Hays Edward Austin Kent Joseph
Philippe Lemercier Laroche Francis Davis Millet Harry Markland Molson Michel Navratil Eino Viljami Panula W.T. Stead Ida Straus Isidor Straus John Borland
Thayer Jr . Frank M. Warren , Sr .
</item 12>

<item 13>
Passengers of the RMS Titanic
Jump up ^ William Hoyt was pulled alive from the water , and onto Lifeboat 14 , and thus is counted among the occupants of this boat ; Hoyt , however , died
during the night and his body was buried at sea by the sailors on board the Carpathia Jump up ^ `` One Victim Legally Dead '' . The New York Times . 27 April
1912 . p. 4 < ! None > Jump up ^ Marion Kenyon was pregnant while on board the Titanic . She delivered a stillborn child sometime in 1912 . Jump up ^ `` Miss
Roberta Elizabeth Mary Maioni '' . Encyclopedia-titanica.org . Retrieved 6 July 2011 . Jump up ^ Mary Marvin was pregnant while on board the Titanic . She gave
birth to a daughter , Margaret , sometime in 1912 . Jump up ^ Traveled using alias : Baron Alfred von Drachstedt ; transferred from second to first class Jump
up ^ ( 2013 ) Alfred Nourney ( ref : # 220 ) Encyclopedia Titanica , ( accessed 17 December 2013 ) Jump up ^ Eloise Smith was pregnant while on board the
Titanic .
</item 13>

<item 14>
Passengers of the RMS Titanic
Frank M. Warren , Sr . George Dennick Wick George Dunton Widener Harry Elkins Widener Duane Williams George Henry Wright Roderick Chisholm Survivors ( last
living ) Rhoda Abbott Trevor Allison Lillian Asplund Madeleine Astor Ruth Becker Lawrence Beesley Karl Behr Dickinson Bishop Mauritz Håkan Björnström -
Steffansson Elsie Bowerman Francis Browne Margaret `` Molly '' Brown Daniel Buckley Alden Caldwell Helen Churchill Candee Charlotte Drake Cardeza Lucile Carter
Gladys Cherry Millvina Dean Margaret Devaney Sir Cosmo Duff - Gordon Lucy , Lady Duff - Gordon Ethel Flora Fortune Dorothy Gibson Archibald Gracie IV Frank John
William Goldsmith Edith Haisman Henry S. Harper Eva Hart Margaret Bechstein Hays Masabumi Hosono J. Bruce Ismay Eleanor Ileen Johnson Louise Laroche Louise Kink
Margaret Mannion Michel Marcel Navratil Alfred Nourney Arthur Godfrey Peuchen Winnifred Quick Marjorie Newell Robb Edith Rosenbaum Noël Leslie ,
</item 14>

<item 15>
Passengers of the RMS Titanic
Although several people managed to reach this lifeboat , three died during the night . When Fifth Officer Harold Lowe and six crewmen returned to the wreck site
after the sinking with an empty lifeboat to pick up survivors , they rescued surviving passengers from Collapsible A , but left the three dead bodies in the
boat : Thomson Beattie , a first - class passenger , and two crew members , a fireman and a seaman . After their retrieval from Collapsible A by Oceanic , the
bodies were buried at sea . Passenger list ( edit ) Breakdown of casualties according to the British Board of Trade report ( click for detail ) The following is
a full list of known passengers who sailed on the maiden voyage of the RMS Titanic . Included in this list are the nine - member Guarantee Group and the eight
members of the ship 's band , listed as both passengers and crew . They are also included in the list of crew members on board RMS Titanic . Passengers are
colour - coded , indicating whether they were saved or perished . The passenger did not survive The passenger survived Survivors are listed with the lifeboat
from which they were known to be rescued .
</item 15>

<item 16>
Passengers of the RMS Titanic
ISBN 978 - 0 - 14 - 004757 - 8 . Jump up ^ `` Passenger List and Survivors of Steamship Titanic '' . United States Senate Inquiry. 30 July 1912 . Retrieved 15
July 2011 . Jump up ^ Hall , Wayne ( 1986 ) . `` Social Class and Survival on the SS Titanic '' ( PDF ) . Social Science & Medicine . 22 ( 6 ) : 687 -- 690 .
Jump up ^ Barratt , Nick ( 2009 ) . Lost Voices From the Titanic : The Definitive Oral History . London : Random House . p. 93 . ISBN 978 - 1 - 84809 - 151 - 1
. Jump up ^ Howells , Richard ( 1999 ) . The Myth of the Titanic . United Kingdom : MacMillan Press . p. 18 . ISBN 978 - 0 - 333 - 72597 - 9 .
</item 16>

<item 17>
Passengers of the RMS Titanic
In 2007 , scientists using DNA analysis identified the body of a small fair - haired toddler , one of the first victims to be recovered by the CS Mackay Bennett
, as Frederick 's youngest child , 19 - month - old Sidney . The Sages , Anderssons and Goodwins all perished in the sinking . The youngest passenger on board
the ship , two - month - old Millvina Dean who , with her parents Bertram Sr. and Eva Dean and older brother Bertram , were emigrating from England to Kansas ,
died in 2009 . She was the last survivor of the Titanic disaster to die . Bertram and Millvina Dean In order to compete with rival shipping company Cunard , the
White Star Line offered their steerage passengers modest luxuries , in the hopes that emigrants would write to relatives back home and encourage them to travel
on White Star Line ships . Third class passengers had their own dining facilities , with chairs instead of benches , and meals prepared by the third class
kitchen staff . On other liners , the steerage passengers would have been expected to bring their own food .
</item 17>

<item 18>
Passengers of the RMS Titanic
Gulf News . 12 April 2012 . Retrieved on 25 December 2013 . Jump up ^ Wang , Amy B. `` Why you 've never heard of the six Chinese men who survived the Titanic .
'' Washington Post . 19 April 2018 . Retrieved 21 April 2018 . ^ Jump up to : `` Boat Reports '' . British Wreck Commissioner 's Inquiry. 30 July 1912 .
Retrieved 24 May 2011 . Jump up ^ Wreck Commissioners ' Court : PROCEEDINGS ON A FORMAL INVESTIGATION ORDERED BY THE BOARD OF TRADE INTO THE LOSS OF THE S.S. ``
TITANIC '' , London 1912 Jump up ^ W. Garzke et al. ( Marine Forensic Panel ( SD 7 ) ) : Titanic , The Anatomy of a Disaster . The Society of Naval Architects
and Marine Engineers , 1997 Jump up ^ Eaton , John P. ; Haas , Charles ( 1999 ) . Titanic : A Journey Through Time . W.W. Norton & Company . p. 85 .
</item 18>

<item 19>
Passengers of the RMS Titanic
( Halifax ) Related Ships RMS Olympic RMS Carpathia HMHS Britannic CS Mackay - Bennett SS Californian Replica Titanic Titanic II Others White Star Line Titanic
Historical Society Encyclopedia Titanica Halomonas titanicae Women and children first SOS Robert Ballard Last remaining survivors of the RMS Titanic disaster
2000 -- 2009 Millvina Dean ( 1912 -- 2009 ) Barbara West ( 1911 -- 2007 ) Lillian Asplund ( 1906 -- 2006 ) Winnifred Quick ( 1904 -- 2002 ) Michel Navratil (
1908 -- 2001 ) 1995 -- 1999 Eleanor Johnson ( 1910 -- 1998 ) Louise Laroche ( 1910 -- 1998 ) Edith Brown ( 1896 -- 1997 ) Eva Hart ( 1905 -- 1996 ) Beatrice
Sandström ( 1910 -- 1995 ) 1990 -- 1994 Robertha `` Bertha '' Watt ( 1899 -- 1993 ) Ellen Shine ( 1891 -- 1993 ) Marjorie Newell ( 1889 -- 1992 ) Louise
</item 19>

<item 20>
Passengers of the RMS Titanic
^ Jump up to : See the list of crew members on board RMS Titanic article for further information . Jump up ^ Madeleine Astor was pregnant while on board the
Titanic . She gave birth to a son , John Jacob VI , on 14 August 1912 . ^ Jump up to : Bracken , Robert ; Findlay , Michael ( 1998 ) . `` Titanic 's very
youngest survivors '' . Voyage . Titanic International Society . 7 ( 27 ) . Jump up ^ Léontine Pauline Aubart was the mistress of Benjamin Guggenheim . Benjamin
Guggenheim died on the sinking . Jump up ^ After the Titanic sank , Thomson Beattie was hauled aboard Collapsible A but he died in the night . His body was
found when the lifeboat was recovered a month later by the Oceanic . Jump up ^ Helen Bishop was pregnant while on board the Titanic . She gave birth to a son ,
Randall Walton , on 8 December 1912 , who died a day after his birth .
</item 20>
=== END ITEM id=3a66d033bb22d4dc ===

=== ITEM id=ef7aac61647282d5 ===
Gold sentences and facts:
Sentence 0: The Rhine -- Herne Canal ( German : Rhein - Herne - Kanal ) is a 45.6 - kilometre - long ( 28.3 mi ) transportation canal in the Ruhr area of North Rhine - Westphalia , Germany , with five canal locks . The canal was built over a period of eight years ( 5 April 1906 - 14 July 1914 ) and connects the harbour in Duisburg on the Rhine ( 51 ° 26 ′ 59 '' N 6 ° 46 ′ 1 '' E ﻿ / ﻿ 51.44972 ° N 6.76694 ° E ﻿ / 51.44972 ; 6.76694 ) with the Dortmund - Ems Canal near Henrichenburg ( 51 ° 37 ′ 1 '' N 7 ° 19 ′ 19 '' E ﻿ / ﻿ 51.61694 ° N 7.32194 ° E ﻿ / 51.61694 ; 7.32194 ) , following the valley of the Emscher . It was widened in the 1980s . The Rhein - Herne canal ship was designed specifically for this canal ; normally of about 1300 -- 1350 ton capacity , it has a maximum draft of 2.50 metres ( 8.2 ft ) , a length of approximately 80 metres ( 260 ft ) , and maximum beam of 9.50 metres ( 31.2 ft ) .
  Fact 0.0: The Rhine-Herne Canal (German: Rhein-Herne-Kanal) is a transportation canal.
  Fact 0.1: The Rhine-Herne Canal is 45.6 kilometres long (28.3 miles).
  Fact 0.2: The Rhine-Herne Canal is in the Ruhr area of North Rhine-Westphalia, Germany.
  Fact 0.3: The Rhine-Herne Canal has five canal locks.
  Fact 0.4: The canal was built over a period of eight years, from 5 April 1906 to 14 July 1914.
  Fact 0.5: The canal connects the harbour in Duisburg on the Rhine with the Dortmund-Ems Canal near Henrichenburg.
  Fact 0.6: The Duisburg harbour is at coordinates 51°26′59″N 6°46′1″E.
  Fact 0.7: The Henrichenburg end is at coordinates 51°37′1″N 7°19′19″E.
  Fact 0.8: The canal follows the valley of the Emscher.
  Fact 0.9: The canal was widened in the 1980s.
  Fact 0.10: The Rhein-Herne canal ship was designed specifically for this canal.
  Fact 0.11: The Rhein-Herne canal ship normally has a capacity of about 1300 to 1350 tons.
  Fact 0.12: The Rhein-Herne canal ship has a maximum draft of 2.50 metres (8.2 ft).
  Fact 0.13: The Rhein-Herne canal ship has a length of approximately 80 metres (260 ft).
  Fact 0.14: The Rhein-Herne canal ship has a maximum beam of 9.50 metres (31.2 ft).

Retrieved items:
<item 1>
Rhine–Herne Canal
The industrial port is ~ 900 by 60 metres ( 2,950 by 200 ft ) and the trading port ~ 500 by 75 metres ( 1,640 by 246 ft ) . A private railway of length 18.4
kilometres ( 11.4 mi ) is operated which is linked to the tracks of the Deutsche Bahn Formerly the port dealt mainly with coal and mining products , now the
port is a major hub for petroleum products and second - largest inland port for cereals in North Rhine - Westphalia . It is operated by the Gelsenkirchener
Logistik - , Hafen - und Servicegesellschaft ( Gelsenkirchener logistics , harbour and service company . ) a subsidiary of Stadtwerke Gelsenkirchen . Port
Grimberg ( edit ) The port at Grimberg Hafen Grimberg ( Port Grimberg ) is on the south canal bank in Gelsenkirchen , near the city boundary to Herne . It was
named after the nearby Castle Grimberg , of which today only the foundations remain .
</item 1>

<item 2>
Rhine–Herne Canal
The terminal is used as a mooring for pleasure craft . It forms part of the Waltrop lock park . Ecosystem ( edit ) Fish that inhabit the canal include European
eel , European carp , zander , carp bream , common roach and common rudd , as well as the less common pike and rainbow trout . Cities ( edit ) Duisburg
Oberhausen Essen Bottrop Gelsenkirchen Herne Recklinghausen Castrop - Rauxel Waltrop Datteln Wikimedia Commons has media related to Rhein - Herne - Kanal .
References and notes ( edit ) Jump up ^ Route A42 of the Federal Motorways now partly follows the route of the disused canal , ie . the section from the port at
the Friedrich der Große coal mine to Bahnhofstraße in Herne .
</item 2>

<item 3>
Rhine–Herne Canal
The canal was built over a period of eight years ( 5 April 1906 - 14 July 1914 ) and connects the harbour in Duisburg on the Rhine ( 51 ° 26 ′ 59 '' N 6 ° 46 ′
1 '' E ﻿ / ﻿ 51.44972 ° N 6.76694 ° E ﻿ / 51.44972 ; 6.76694 ) with the Dortmund - Ems Canal near Henrichenburg ( 51 ° 37 ′ 1 '' N 7 ° 19 ′ 19 '' E ﻿ / ﻿
51.61694 ° N 7.32194 ° E ﻿ / 51.61694 ; 7.32194 ) , following the valley of the Emscher . It was widened in the 1980s .
</item 3>

<item 4>
Rhine–Herne Canal
From here maintenance and repair work are organised and performed . Oberhausen marina ( edit ) The Oberhausen marina is a yacht port opened in 2004 in close
proximity to the CentrO shopping centre . The port has a water depth of 2.5 metres ( 8.2 ft ) and over 13 bridges . Also at the Oberhausen marina are the
attractions Sealife Oberhausen and Oberhausen Modellbahn World . City port of Essen ( edit ) The Stadthafen Essen ( City port of Essen ) is the youngest port on
the Rhine -- Herne Canal opened in 1934 by the city of Essen , and operated since 1987 by Stadtwerke Essen .
</item 4>

<item 5>
Rhine–Herne Canal
Rhine -- Herne canal - wikipedia Rhine -- Herne canal Jump to : navigation , search View from the Gasometer Oberhausen The Rhine -- Herne Canal ( German : Rhein
- Herne - Kanal ) is a 45.6 - kilometre - long ( 28.3 mi ) transportation canal in the Ruhr area of North Rhine - Westphalia , Germany , with five canal locks .
</item 5>

<item 6>
Rhine–Herne Canal
The 6,900 - square - metre ( 1.7 - acre ) harbor basin was built from 1897 to 1898 when the section of the canal ( the then branch channel of the Dortmund - Ems
Canal ) , was already flooded . In 1912 , at the colliery port handled 360,096 tonnes of goods . In 1913 the docks expanded . Because of mining subsidence by
1954 the quaywall had to be increased by 2.50 metres ( 8.2 ft ) . In the 1980s , it was leased to Automobil - und Motorbootsport - Club Castrop - Rauxel e . V (
The car and motorboat club of Castrop - Rauxel ) and is used from recreational boating , being no longer used by Ruhrkohle AG , and contains many small boats .
The former mine railway , which starts at the harbour is now a walking and biking trail .
</item 6>

<item 7>
Rhine–Herne Canal
A possible reconstruction of the sluice gate was commissioned in 1914 with the canal opening . Instead of the old sluice of 165 metres ( 541 ft ) in length and
10 metres ( 33 ft ) in breadth a new sluice chamber with a usable length of 190 metres ( 620 ft ) and a breadth of 12 metres ( 39 ft ) were commissioned , so
that bigger ships with lighters ( barges ) as specified in Euro class II can pass through the sluice gates . Ports ( edit ) Duisburg ( edit ) Main article :
Duisburg § Duisburg Port The canal begins in Duisburg along with the Schifffahrtskanal ; connected to land by three bays of the Kanalhafen , and to the rest of
the world via the Rhine . The Rhine - Herne Canal headquarters is in the Meiderich district of Duisburg , it serves as the water and shipping management canal
and its locks from Essen to Herne . From here maintenance and repair work are organised and performed .
</item 7>

<item 8>
Rhine–Herne Canal
Contents ( hide ) 1 Water system 2 Locks 2.1 Duisburg - Meiderich sluicegate 3 Ports 3.1 Duisburg 3.2 Oberhausen marina 3.3 City port of Essen 3.4 City port of
Gelsenkirchen 3.5 Port Grimberg 3.6 Ports Wanne west and Wanne east 3.7 City port of Recklinghausen 3.8 Port of the Frederick the Great mine 3.9 Port of the
King Ludwig mine 3.10 Port Victor 3.11 Port Rütgers 3.12 Port Luck 3.13 Port Marmorit 3.14 Waltrop lock park 4 Ecosystem 5 Cities 6 References and notes Water
system ( edit ) The distribution of water in the canal is realised through five pump stations . Located at Duisburg - Meiderich , Oberhausen , Gelsenkirchen ,
Wanne - Eickel and East Herne , they pump water from the Rhine into the canal at each stage .
</item 8>

<item 9>
Rhine–Herne Canal
Jump up ^ Stadthafen Essen route-industriekultur.de Jump up ^ Hafen Gelsenkirchen hafen-ge.de Jump up ^ Stadthafen Gelsenkirchen route-industriekultur.de Jump
up ^ Hafen Grimberg und Erzbahn route-industrielkultur.de ^ Jump up to : Westhafen Wanne is more clearly on the north bank of the canal , with Osthafen Wanne
almost directly opposite on the south bank . Both are just east of the Schleuse Wanne - Eickel ( Wanne - Eickel lock ) Jump up ^ In German the port is named
Stadthafen Recklinghausen ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost
multimap.com ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost maps.google.co.uk Jump
up ^ Hafen Victor route-industriekultur.
</item 9>

<item 10>
Rhine–Herne Canal
The port consists of a doubled sided canal side quay together with a harbour port at right angles onto the canal , which together form a water area of 63,000
square metres ( 680,000 sq ft ) with associated dock - land of 300,000 square metres ( 3,200,000 sq ft ) The dock handles bulk goods such as solid mineral fuels
, petroleum and chemical products , stone , earth and iron and steel as well as recyclable materials , and is an important transhipment point . City port of
Gelsenkirchen ( edit ) The port of Gelsenkirchen The port of the city of Gelsenkirchen ( Stadthafen Gelsenkirchen ) was opened in July 1914 and is the oldest
port on the Rhine -- Herne Canal . The port has two docks branched from the canal situated just east of the lock at Gelsenkirchen and has a water surface of
117,800 square metres ( 1,268,000 sq ft ) .
</item 10>
=== END ITEM id=ef7aac61647282d5 ===

=== ITEM id=2c77a74003bdd4c1 ===
Gold sentences and facts:
Sentence 0: A third series was confirmed to be in production by writer Simon Nye at the BFI and Radio Times Television Festival on 8 April 2017 . He described the third series as having `` some exotic new animals '' , and that production would begin in three weeks ' time , upon Keeley Hawes 's arrival in Corfu for filming . It will be set in 1937 .
  Fact 0.0: A third series was confirmed to be in production by writer Simon Nye.
  Fact 0.1: Simon Nye confirmed the third series at the BFI and Radio Times Television Festival on 8 April 2017.
  Fact 0.2: Simon Nye described the third series as having some exotic new animals.
  Fact 0.3: Simon Nye said production of the third series would begin in three weeks' time.
  Fact 0.4: Production of the third series would begin upon Keeley Hawes's arrival in Corfu for filming.
  Fact 0.5: The third series will be set in 1937.

Retrieved items:
<item 1>
The Durrells
The Durrells - wikipedia The Durrells Jump to : navigation , search The Durrells Genre Comedy - drama Based on The Corfu Trilogy by Gerald Durrell Written by
Simon Nye Theme music composer Ruth Barrett Country of origin United Kingdom Original language ( s ) English No. of series No. of episodes 12 Production
Executive producer ( s ) Lee Morris Sally Woodward Gentle Simon Nye Producer ( s ) Christopher Hall Cinematography Julian Court , James Aspinall Running time 46
-- 47 minutes Production company ( s ) Sid Gentle Films Masterpiece co-production Release Original network ITV Picture format 16 : 9 1080i Audio format Stereo
Original release 3 April 2016 ( 2016 - 04 - 03 ) -- present External links Website The Durrells ( also known as The Durrells in Corfu on American television )
is a British comedy - drama series based on Gerald Durrell 's three autobiographical books about his family 's four years ( 1935 -- 1939 ) on the Greek Island
of Corfu , which began airing on 3 April 2016 .
</item 1>

<item 2>
The Durrells
However , the appeal becomes ever distant to see upon their arrival . An austere life involves her attempting to withstand her three sons ' and daughter 's lack
of regard for anything other than their own interests , with Gerry befriending an animal lover and forming an exponentially growing menagerie ; Leslie 's
penchant for using firearms , until an incident compels him to give it up and search for love ; Margo discovering the local community 's less - than -
favourable attitudes toward women ; and Larry 's attempts to quell his mother proving this beyond a doubt ; all begins with a welcoming local man , Spiros ,
whose unintentional gift of a housemaid is somewhat fleetingly relieving for Louisa , until her children inevitably get in the way .
</item 2>

<item 3>
The Durrells
Purveying homemade British food does n't work at first , before Spiros ' advice on how to approach the Greek boosts sales . However , news her produce has
resulted in food poisoning in the local residents is not well - received , but after discovering Vasilia has contaminated their food due to perceiving Louisa as
a rival in her attempts to repair a past relationship with Hugh , warns her off - and the whole situation absolves Larry of his chronic writer 's block , using
the situation as inspiration for his next novel . Meanwhile , Gerry becomes preoccupied with finding otters , and when his mission to get up close to one is
foiled by its death in a trap , he resolves to set up an otter breeding programme , while he develops hatred towards work - inept Leslie after he inadvertently
shoots dog Roger ; acne prompts appearance concerns for Margo , who has gained a boyfriend in monk Pavlos , but is disheartened in learning of his vow of
celibacy , and dabbles in exploring how to become a nun in response .
</item 3>

<item 4>
The Durrells
Jump up ^ The episode 's world premiere date was at the BFI and Radio Times Television Festival on 8 April 2017 . Series 3 ( 2018 ) ( edit ) ( 1937 ) A third
series was confirmed to be in production by writer Simon Nye at the BFI and Radio Times Television Festival on 8 April 2017 . He described the third series as
having `` some exotic new animals '' , and that production would begin in three weeks ' time , upon Keeley Hawes 's arrival in Corfu for filming . It will be
set in 1937 . Reception ( edit ) Reception to the first episode was positive , with Gerard O'Donovan ( The Telegraph ) calling it `` a series that 's not only
sun - drenched and liberating , but also catches its source material 's high good humour without labouring it and weaves an authentic sense of the innocent
exoticism of the original , '' before awarding it four stars .
</item 4>

<item 5>
The Durrells
The series is written by Simon Nye , directed by Steve Barron and Roger Goldby , and produced by Christopher Hall . The executive producers are Lee Morris and
Sally Woodward Gentle. Lee Durrell , Gerald Durrell 's widow and director of the Durrell Wildlife Conservation Trust , acted as consultant . The series is
partly filmed on Corfu and at Ealing Studios in London . Contents ( hide ) 1 Story 2 Characters 3 Series overview 4 Episodes 4.1 Series 1 ( 2016 ) 4.2 Series 2
( 2017 ) 4.3 Series 3 ( 2018 ) 5 Reception 6 Broadcast 7 See also 8 References 9 External links Story ( edit ) The series begins in 1935 , when Louisa Durrell
suddenly announces that she and her four children will move from Bournemouth to the Greek island of Corfu . Her husband has died some years earlier and the
family is experiencing financial problems . A Homeric battle ensues as the family adapts to life on the island which , despite a lack of electricity , is cheap
and an earthly paradise .
</item 5>

<item 6>
The Durrells
10 `` Episode 4 '' Edward Hall Simon Nye 14 May 2017 ( 2017 - 05 - 14 ) 5.96 The Durrells find themselves shut in when a torrential rainstorm hits Corfu , and
not only are the family dealing with the grumpiness emerging from Larry 's affliction with the mumps , but the unusual Mrs. Haddock ( arriving with Aunt
Hermione ) , who claims she is able to be in contact with the dead , and offers to conduct a seance for Louisa to engage with her deceased husband . Donald 's
insistence in conducting his tutoring duties proves annoying to Gerry , while Leslie 's aggravation grows as his indoors reclusion continues , and Margo 's also
, as her acne troubles remain unsolved .
</item 6>

<item 7>
The Durrells
com The Durrells at epguides.com Retrieved from `` https://en.wikipedia.org/w/index.php?title=The_Durrells&oldid=821474747 '' Categories : 2016 British
television programme debuts 2010s British drama television series English - language television programs ITV television dramas Television series set in the
1930s Television shows set in Greece Hidden categories : Use dmy dates from April 2016 Use British English from April 2016 Talk Contents About Wikipedia Español
Français Italiano Edit links This page was last edited on 20 January 2018 , at 18 : 24 . About Wikipedia
</item 7>

<item 8>
The Durrells
Jump up ^ Huntman , Ruth ( 26 March 2016 ) . `` Gerald Durrell was my hero ... I married him for his zoo '' . The Guardian . Retrieved April 26 , 2017 . Jump up
^ `` SUNNIER CLIMES . Where is The Durrells filmed ? Corfu locations and Mediterranean settings for the ITV drama '' . The Sun . 28 May 2017 . Retrieved 27
December 2017 . Jump up ^ Travis , Ben ( 23 April 2017 ) . `` The Durrells , Series 2 : cast , locations , and three other things to know as the Keeley Hawes
drama returns '' . London Evening Standard . Retrieved 27 December 2017 . ^ Jump up to : `` BARB - Weekly Top 10 Programmes '' . Broadcasters ' Audience
Research Board . Retrieved 9 May 2016 . Jump up ^ `` BARB - Weekly Top 30 Programmes '' . Broadcasters ' Audience Research Board . Retrieved 9 May 2016 .
</item 8>

<item 9>
The Durrells
Larry finds himself stuck when Nancy insists they must move to England together , while he is hesitant to leave his family behind . Leslie suffers an injury
perusing Gerry 's makeshift zoo , leading Gerry to question his future caging animals . Margo attempts to relieve the Countess of her agoraphobia by inviting
her to the wedding party . Series 2 ( 2017 ) ( edit ) ( 1936 ) No . overall No. in series Title Directed by Written by Original air date UK viewers ( millions )
7 `` Episode 1 '' Steve Barron Simon Nye 23 April 2017 ( 2017 - 04 - 23 ) 7.32 One year has passed , and Louisa is fed up with being poor ; to satisfy their new
contemptuous landlady Vasilia , who repossesses the family 's chairs over non-payment of rent , she sets up a market stall , the failure of which at first is
taken by delight by fellow Briton Hugh Jarvis , who proceeds to try and woo her after the family uses his olive - pressing services .
</item 9>

<item 10>
The Durrells
12 6 `` Episode 6 '' Edward Hall Simon Nye 28 May 2017 ( 2017 - 05 - 28 ) 5.57 Three different children are born as a fraught Leslie is on hand to help
Lugaretzia 's daughter give birth , Louisa aids with Florence 's , and Gerry is overwhelmed with exuberance at the prospect of some otter cubs - all of which ,
as well as Corfu 's rich culture and wildlife , helps Louisa realise she should refuse to fulfill Hugh 's wish for the two of them to return to England . Hugh ,
however , finds himself in a more dangerous situation , as Vasilia , in a last - ditch attempt to win him back , and in a frantic displeasing at his choosing of
Louisa , stabs him , and flees ; Larry turns up at her doorstep for one last liaison , and she rejects him , adding more disappointment to his day as he later
discovers he has missed everything exciting , an opinion soon put to rest when Donald , prior to leaving Corfu , engages in a fight with Margo 's conceited new
lover , Zoltan .
</item 10>

<item 11>
The Durrells
Jump up ^ `` Twitter - ITV Media '' . Twitter . Retrieved 11 April 2016 . Jump up ^ `` Digital Spy - Forums - The Ratings Thread ( Part 67 ) '' . Digital Spy
Forums . Retrieved 11 April 2016 . Jump up ^ `` BARB - Weekly Top 10 Programmes ( w / e 3rd April 2016 ) '' . Broadcasters ' Audience Research Board . Retrieved
11 April 2016 . Jump up ^ `` ITV Media - Press Releases - `` ITV recommissions hit drama The Durrells '' `` . ITV Media . Retrieved 16 April 2016 . Jump up ^ ``
ITV Press Centre - `` More Sun , Sea and Animals as the cast of The Durrells return to Corfu to film the second series of the ITV drama '' `` . ITV Press Centre
. ITV . Retrieved 12 August 2016 . Jump up ^ `` IMDb - The Durrells '' . Internet Movie Database . Retrieved 12 August 2016 .
</item 11>

<item 12>
The Durrells
The show and its episodes attained high ratings on IMDb , around 8 / 10 . BROADCAST ( edit ) Internationally , the series was acquired in Australia by the Seven
Network and premiered on 24 August 2016 . In the United States , PBS began airing the show , retitled as The Durrells in Corfu , on 16 October 2016 at 8pm . The
Durrells started screening in New Zealand on 26 October 2016 on Prime TV . In Canada , the Canadian Broadcasting Corporation began airing Series 1 on 13
September 2017 . In Spain , the series has been acquired by the streaming platform Filmin . A third series of The Durrells was announced by writer Simon Nye at
the BFI and Radio Times Television Festival on 8 April 2017 . It began filming in May 2017 and is expected to air on ITV in the Spring of 2018 .
</item 12>

<item 13>
The Durrells
Characters ( edit ) Main Keeley Hawes as Louisa Durrell Milo Parker as Gerry Durrell Josh O'Connor as Larry Durrell Daisy Waterstone as Margo Durrell Callum
Woodhouse as Leslie Durrell Lucy Black as Florence Petrides Yorgos Karamihos as Dr. Theo Stephanides Alexis Georgoulis as Spiros Halikiopoulos Leslie Caron as
Countess Mavrodaki Ulric von der Esch as Sven Lundblad Anna Savva as Lugaretzia Errika Bigiou as Vasilia ( series 2 ) Recurring James Cosmo as Captain Creech
Maximilian Befort as Max Manolis Emmanouel as Sotos Andrew Bicknell as Headmaster Graham Seed as Mr Trevitt Liz Watts as Nancy Ben Hall as Donald Hara - Joy
Ermidi as Alexia Yorgos Tryfonas as Market Trader Nick Orestis Chaniotakis as Monk Arsenis Grimmas as Guest House Manager Spiros Kasfikis as Durrell 's House
Owner Daniel Lapaine as Hugh Jarvis Series overview ( edit ) Season Episodes Season Premiere Season Finale 6 3 April 2016 ( 2016 -
</item 13>

<item 14>
The Durrells
5 5 `` Episode 5 '' Roger Goldby Simon Nye 1 May 2016 ( 2016 - 05 - 01 ) 6.93 A visit from some priggish relatives seems to deem the family 's immigration to
Corfu more temporary than first thought , and Louisa 's aunt 's insistence that they must return to England is made even more demanding by the revelation of her
relationship with Sven . Larry , despondent at the rejection of his novel by publishers , subdues himself into a life of labour -- soon discovering his
ineptness . Margo tries to balance her devotion to the Countess and her growing adoration for her gardener , and Gerry 's plans to embark into the world of
conservation are thrown into disarray by his attempts to feed his adopted baby owls . 6 6 `` Episode 6 '' Roger Goldby Simon Nye 8 May 2016 ( 2016 - 05 - 08 )
6.58 The family 's concerns over Sven 's true intentions are brought to light when Louisa realises that Sven 's romantic feelings for her are merely a ruse to
hide his homosexuality .
</item 14>

<item 15>
The Durrells
See also ( edit ) Gerald Durrell 's Corfu trilogy books : My Family and Other Animals ( 1956 ) Birds , Beasts , and Relatives ( 1969 ) The Garden of the Gods (
1978 ) My Family and Other Animals , a 1987 BBC series based on the Corfu trilogy by Durrell My Family and Other Animals , a 2005 BBC telemovie based on the
1956 book by Durrell References ( edit ) Jump up ^ `` Early life of Gerald Durrell comes to TV screens soon '' . Jersey Evening Post . 24 March 2016 . Retrieved
1 April 2016 . Jump up ^ `` ITV commissions new six - part drama The Durrells '' . ITV Press Centre . 18 June 2015 . Retrieved 1 April 2016 . Jump up ^ `` The
Durrells ( TV Series 2016 -- ) '' . Internet Movie Database . Retrieved 1 April 2016 . Jump up ^ Huntman , Ruth ( 26 March 2016 ) .
</item 15>

<item 16>
The Durrells
`` Episode 2 '' Steve Barron Simon Nye 10 April 2016 ( 2016 - 04 - 10 ) 7.69 As Louisa deals with a despondent Margo , suffering from unrequited love and the
middling advice from her siblings , Gerry 's continuing disregard for education and his animal collection gaining more than first hoped and Spiros ' attempts to
take her mind off her money troubles ( involving disappointing results from foraging , both for food and saleable items ) and disintegrating house , Larry ends
up requiring some rudimentary medical care from an unexpected source . `` Episode 3 '' Steve Barron Simon Nye 17 April 2016 ( 2016 - 04 - 17 ) 7.58 Louisa ,
alongside trying to avoid Sven following an argument , begins to worry over Gerry 's burgeoning relationship with a convict and , attempting to investigate the
cause of his imprisonment , finds the two stealing from the Countess 's goldfish pond . After finding she is not cut out for working at the surgery , Margo
strikes up a friendship with the Countess .
</item 16>

<item 17>
The Durrells
Season Episodes Season Premiere Season Finale 6 3 April 2016 ( 2016 - 04 - 03 ) 8 May 2016 ( 2016 - 05 - 08 ) 6 23 April 2017 ( 2017 - 04 - 23 ) 28 May 2017 (
2017 - 05 - 28 ) Episodes ( edit ) Series 1 ( 2016 ) ( edit ) ( 1935 ) No . overall No. in series Title Directed by Written by Original air date UK viewers (
millions ) `` Episode 1 '' Steve Barron Simon Nye 3 April 2016 ( 2016 - 04 - 03 ) 8.81 The island of Corfu 's distinct contrast with England is what enthrals
Bournemouth mother Louisa Durrell to uproot her disenchanted family from a life of no prospects and venture into one with a lessened need for conformity .
However , the appeal becomes ever distant to see upon their arrival .
</item 17>

<item 18>
The Durrells
Internet Movie Database . Retrieved 12 August 2016 . Jump up ^ Knox , David ( 30 June 2016 ) . `` Seven picks up UK drama The Durrells '' . TV Tonight .
Retrieved 27 August 2016 . Jump up ^ Dunk , Tiffany ( 24 August 2016 ) . `` Seven takes punt that The Durrells can recreate Downton Abbey 's huge success '' .
news.com.au . Retrieved 27 August 2016 . Jump up ^ `` Screener - TV Listings - `` The Durrells in Corfu on Masterpiece '' `` . 8 October 2016 . Retrieved 8
October 2016 . Jump up ^ `` CBC ANNOUNCES FALL 2017 BROADCAST PREMIERE DATES FOR NEW AND RETURNING TELEVISION SERIES '' . CBC Media Centre . Jump up ^ `` Los
Durrell '' . Retrieved 27 September 2017 . Jump up ^ 28 day data : 7,247,000 on ITV , 1,218,000 on ITV HD and 343,
</item 18>

<item 19>
The Durrells
8 `` Episode 2 '' Steve Barron Simon Nye 30 April 2017 ( 2017 - 04 - 30 ) 6.61 After Gerry goes missing , Louisa feels she has become too complacent in her
parenting and has let her family down , particularly Larry , who is feeling downcast at the lack of response following the publication of his novel . While she
attempts to drum up support for Larry 's novel by disemminating leaflets for a reading , she resolves to give Gerry a proper education by hiring Spiros as a
tutor , who transpires to be more stringent in teaching as she thought . However , the book reading draws a marginal crowd , and Larry chides his mother for the
failure , and her generally lacklustre parenting , both before and after he receives mail praising his novel ; as a result of this and Gerry 's magpies stealing
pages of his next novel 's manuscript , Larry makes the decision to leave home .
</item 19>

<item 20>
The Durrells
11 5 `` Episode 5 '' Edward Hall Simon Nye 21 May 2017 ( 2017 - 05 - 21 ) 5.49 A hastily , and ill - advisedly , thrown together cricket match does nothing to
soothe relations between the factions of the Greek and the English ex-pats - Spiros and Hugh , to be more specific - and actually works to exacerbate them .
Larry is determined to use his Britishness to repel Vasilia ( whose determination for the two of them to get married is forced upon him ) , who at first finds
his attempts charming , but her capricious nature gets the better of her and purposely kisses Hugh in full view of Louisa , prompting her to develop doubts over
the future of their relationship , and him to , in a desperate effort to keep her , speak of his intentions they should move back home to England . Meanwhile ,
Gerry finds teasing Donald with in - efficacious methods of winning over Margo a welcome distraction from his persistent attitude they must work .
</item 20>
=== END ITEM id=2c77a74003bdd4c1 ===

=== ITEM id=602156a95729acbe ===
Gold sentences and facts:
Sentence 0:  In 1972, a grant from the Eleanor and John Y. Brown Jr., Foundation led to the construction of the current facility.
  Fact 0.0: The Eleanor and John Y. Brown Jr. Foundation gave a grant in 1972.
  Fact 0.1: The 1972 grant from the Eleanor and John Y. Brown Jr. Foundation led to the construction of the current facility.
Sentence 1:  He served as the 55th governor of Kentucky from 1979 to 1983, although he may be best known for building Kentucky Fried Chicken (KFC) into a multimillion-dollar restaurant chain.
  Fact 1.0: The 55th governor of Kentucky served from 1979 to 1983.
  Fact 1.1: The 55th governor of Kentucky may be best known for building Kentucky Fried Chicken (KFC) into a multimillion-dollar restaurant chain.

Retrieved items:
<item 1>
Sanders–Brown Center on Aging
The Sanders–Brown Center on Aging at the University of Kentucky in Lexington, Kentucky, is responsible for research, education and service programs in aging.

 The program was founded in 1963 with the creation of the Council on Aging.

 In 1972, a grant from the Eleanor and John Y. Brown Jr., Foundation led to the construction of the current facility.

 The center was named for the Browns and his then-business partner, (Col.) Harlan Sanders.

 The four-story brick and concrete structure fronts South Limestone at the edge of the medical campus.

 The complex features 32 research laboratories that employs more than 150.
</item 1>

<item 2>
Panera Bread
Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.

 Its headquarters are in Sunset Hills, Missouri, a suburb of St. Louis, and operates as Saint Louis Bread Company in the St. Louis metropolitan area.

 Offerings include soups, salads, pasta, sandwiches, specialty drinks, and bakery items.
</item 2>

<item 3>
Prem Ganapathy
Prem Ganapathy is an Indian entrepreneur and businessman.

 He is the founder of the restaurant chain Dosa plaza.

 Starting with meager investment, he expanded Dosa plaza into a restaurant chain with 45 outlets in India, New Zealand, Oman, and UAE.
</item 3>

<item 4>
Mike Long (American businessman)
Mike Long is an American business man, former CEO of several public companies, and currently a founding partner of Sulgrave Partners LLC.

 He served as the President and Chief Executive Officer of Continuum, an Austin, Texas IT consulting company, from 1991 to 1997, having started with Continuum
as a Director in 1983.

 In 1997, Long was named CEO of Healtheon Corporation (now WebMD), succeeding former CEO David Schnell.

 Long oversaw Healtheon's initial public offering, traveling between Europe and the United States to woo investors.

 Long was able to secure the required investment funds, and saw Healtheon's stock price rise from $8 to a high of $120.

 In 2002, Long was recruited to fix the financial struggles of Move, Inc., a company plagued by more than $4 billion in lawsuits and hemorrhaging tens of
millions of dollars a quarter.

 As Chief Executive Officer, Long was able to revive Homestore, Inc., by changing the business model, rebranding the company as Move, Inc. and returning it to
profitability.
</item 4>

<item 5>
Benjamin A. Rogge
Rogge served for many years as a Liberty Fund trustee.

 Thomas Sowell gives Rogge credit for encouraging him to write a book on economics and race.

 Rogge also was a frequent presenter at the seminars of the Foundation for Economic Education (FEE).

 FEE's founder, Leonard Read, thought of Rogge as Read's eventual successor, an outcome prevented by Read outliving Rogge.

 An extended (but somewhat grainy) video clip of a Rogge FEE lecture on "Competition and Monopoly" on YouTube illustrates the dry wit that made him a popular
speaker.

 Rogge attended 13 meetings of the influential international Mont Pelerin Society.

 Rogge helped produce, and narrated, a documentary on Adam Smith that was funded by Liberty Fund.

 Rogge wrote the introduction to a collection of quotations from Adam Smith.

 A collection of Rogge's speeches, often on topics in economics or education, was published under the title "Can Capitalism Survive?"

 Wabash College, where he taught for many years, established a speaker series in his honor.
</item 5>

<item 6>
Benjamin A. Rogge
Benjamin A. Rogge (June 18, 1920 – November 17, 1980) was an American economist, college administrator, and libertarian writer, speaker and foundation advisor.

 Rogge received an A.B. degree from Hastings College and an M.A. from the University of Nebraska Lincoln.

 Rogge received his PhD in economics from Northwestern.

 At Wabash College, Rogge taught in the summer Institute for Professional Development, in addition to his usual teaching in economics.

 Rogge co-authored an economics principles textbook with John Van Sickle.

 One strength of the text is the account that it gives of Joseph Schumpeter's process of creative destruction.

 Rogge helped organize a series of lectures by Milton Friedman at Wabash that were eventually developed into Friedman's "Capitalism and Freedom" book.

 Much later, Rogge participated in a brainstorming session for Friedman's Free to Choose television series.

 Liberty Fund was founded with money from Pierre Goodrich, who sought advice from Rogge during the Fund's early years.

 Rogge served for many years as a Liberty Fund trustee.
</item 6>

<item 7>
Tudor's Biscuit World
Tudor's Biscuit World is a restaurant chain based in Huntington, West Virginia, most commonly found in West Virginia.

 Many West Virginia locations share a building with Gino's Pizza and Spaghetti, although the chain is more extensive than Gino's (which is exclusive to West
Virginia), having locations in southern Ohio, eastern Kentucky, and southwestern Virginia.

 In 2016 a franchise was opened in Panama City, Florida.

 Tudor's serves biscuits, biscuit sandwiches, homestyle breakfasts and dinners, muffins, and several side dishes.

 The chain was originally based in Charleston, West Virginia and many of the biscuit sandwiches are named for sports teams of interest in that area, including
teams at Marshall University, West Virginia University, and The University of Charleston.
</item 7>

<item 8>
List of fast food restaurant chains
The following is a list of notable current and former fast food restaurant chains, as distinct from fast casual restaurants (see List of casual dining
restaurant chains), coffeehouses (see List of coffeehouse chains), ice cream parlors (see List of ice cream parlor chains), and pizzerias (see List of pizza
chains).
</item 8>

<item 9>
Americana Manhasset
International fashion designer labels and luxury goods companies—Hermes, Dior, Cartier, Bottega Veneta, Chanel, Fendi, Gucci, Louis Vuitton, MaxMara, Celine,
Tiffany & Co., and Prada—maintain a total of more than 60 retail stores and restaurants on a 220000 sqft site surrounded by gardens designed by Oheme van
Sweden.

 Peter Marino is Americana Manhasset's master architect.
</item 9>

<item 10>
Rubin Schron
Rubin Schron, who goes by Ruby, is a New York City real estate investor, landlord and the founder of Cammeby's International Group.

 He has a personal net worth of well over $10 billion, according to data company Real Capital Analytics.

 The portfolio of Cammeby's, which Schron founded in 1967, includes office buildings, market-rate and government-subsidized apartment complexes, nursing homes,
the 16-building complex in Sunset Park now known as Industry City, a stake in the bottom half of Woolworth Building and industrial properties scattered across
Long Island.

 In 2013, Schron made an unsolicited and unsuccessful offer to buy the Empire State Building for $2 billion, but he has not had problems closing many other
deals throughout his long career.

 In 2003, an investment group led by Schron paid $600 million for a portfolio of about 6,000 outer-borough apartments from Donald Trump.
</item 10>

<item 11>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 11>

<item 12>
Rochelle Buffenstein
Rochelle (Shelley) Buffenstein is a staff scientist at Calico, an Alphabet, Inc. funded research outfit investigating aging.

 Previously, she had been a professor of Physiology at theBarshop Institute for Longevity and Aging Studies at the University of Texas Health Science Center at
San Antonio.

 Her research focuses on comparative vertebrate physiology, energetics, cancer biology, and aging.

 She has worked with marsupials, mole-rats, tenrecs, bats, subterranean mammals, and primates.

 Her best known work involves exceptional aging -- specifically, why naked mole-rats live for so much longer than other rodents.

 Her lab has investigated theories of aging including oxidative damage theory, the advanced glycation end product theory, and the telomere theory.
</item 12>

<item 13>
McAlister's Deli
McAlister's Deli is an American chain of fast casual restaurants founded in 1989 in Oxford, Mississippi by retired dentist Dr. Don Newcomb.

 There are currently over 400 locations in 26 states, ranging from Virginia in the East to Florida in the South to Arizona in West to Michigan in the North.

 The menu includes deli sandwiches, "Texas-size" spuds (baked potatoes), soups, salads, and desserts, as well as catering items such as sandwich trays and boxed
lunches.

 The chain is also known for its McAlister's Famous Sweet Tea, which is available by the glass or by the gallon.
</item 13>

<item 14>
John Y. Brown Jr.
John Young Brown Jr. (born December 28, 1933) is an American politician, entrepreneur, and businessman from the U.S. state of Kentucky.

 He served as the 55th governor of Kentucky from 1979 to 1983, although he may be best known for building Kentucky Fried Chicken (KFC) into a
multimillion-dollar restaurant chain.
</item 14>

<item 15>
Aladdin's Eatery
Aladdin's Eatery is a chain of franchised restaurants in the American Midwest and South-East, specializing in Lebanese cuisine.

 Adapted to American tastes, the sites are fast casual restaurants that also offer take out.
</item 15>

<item 16>
VIP's
VIP's, alternatively written Vip's, is a defunct restaurant chain in the Western United States that operated from 1968 until the late 1980s, based in Salem,
Oregon.

 With more than 50 locations, it was once the largest restaurant chain based in Oregon.

 It was a Denny's-style restaurant, a type that was commonly known at that time as a "coffee shop" but is now more commonly known as a casual dining restaurant.

 Most restaurants were located near freeways and were open 24 hours.

 At its peak, the chain had locations in five states: Oregon, Washington, Idaho, Nevada and northern California.
</item 16>

<item 17>
David Snowdon
David A. Snowdon (born 1952), is an epidemiologist and professor of neurology at the Sanders-Brown Center on Aging at the University of Kentucky.

 His research interests include antioxidants and aging, and the neuropathology of Alzheimer's disease, especially predictive factors in early life and the role
of brain infarction.
</item 17>

<item 18>
Gino's Hamburgers
Gino's Hamburgers was a fast-food restaurant chain founded in Baltimore, Maryland, by Baltimore Colts defensive end Gino Marchetti and running back Alan Ameche,
along with their close friend Louis Fischer, in 1957.

 A new group of restaurants under the Gino's name involving some of the principals of the original chain was started in 2010.
</item 18>

<item 19>
Charles A. Agemian
Charles A. Agemian (July 22, 1909 – March 30, 1996) was an American banker who took early retirement from Chase Manhattan Bank, where he was executive vice
president of operations, to become chairman and chief executive officer of the Hackensack Trust Co., which later was renamed Garden State National Bank.
</item 19>

<item 20>
Chicken in the Rough
Chicken in the Rough, also known as Beverly's Chicken in the Rough, is a fried chicken restaurant chain and former franchise.

 It was one of the earliest restaurant chain franchises in the United States.

 Chicken in the Rough was founded by Beverly and Rubye Osborne in 1936 in Oklahoma City, and the restaurant's specialty half-fried chicken dish was also created
in 1936.

 The dish itself was also referred to as "Chicken in the Rough", and consisted of a half fried chicken, shoestring potatoes and a biscuit with honey.

 Three restaurants presently serve the dish today, located in Port Huron, Michigan and Canadian neighbor Sarnia, Ontario.

 The chain's logo was an image of a rooster smoking a cigar and carrying a golf club.

 The chain also used a logo of "Chicken's Caddie", which depicted a chick acting as a golf caddie, stating "I'll gladly be fried for Chicken in the Rough".
</item 20>
=== END ITEM id=602156a95729acbe ===
