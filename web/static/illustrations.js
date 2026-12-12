/* Minimalist monoline food line-art SVG stamps with soft pastel lavender & sky-blue accents */

(function () {
  const INK = "#252A42";
  const LAVENDER = "#DCE1FA";
  const SKY = "#D7ECFB";

  function wrap(size, body, extraClass = "") {
    const cls = extraClass ? ` class="food-art ${extraClass}"` : ' class="food-art"';
    return `<svg${cls} width="${size}" height="${size}" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">${body}</svg>`;
  }

  const FoodArt = {
    cloche(size = 24, extraClass = "") {
      return wrap(
        size,
        `
        <circle cx="26" cy="26" r="11" fill="${LAVENDER}" />
        <path d="M9 32H39" stroke="${INK}" stroke-width="1.8" stroke-linecap="round"/>
        <path d="M12 32C12 22.6 17.4 17 24 17C30.6 17 36 22.6 36 32" stroke="${INK}" stroke-width="1.8" stroke-linecap="round"/>
        <circle cx="24" cy="14" r="2.2" fill="${SKY}" stroke="${INK}" stroke-width="1.6"/>
        <path d="M18 9.5C18 7.8 19.5 7 19.5 5.5" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M29 10.5C29 9 30.5 8 30.5 6.5" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        `,
        extraClass
      );
    },

    taco(size = 44, extraClass = "") {
      return wrap(
        size,
        `
        <path d="M10 31C10 21 16.5 15 26 15C35 15 40 21 40 31H10Z" fill="${LAVENDER}" transform="translate(2, 2)"/>
        <path d="M8 32C8 21.5 14.8 15 24 15C33.2 15 40 21.5 40 32Z" stroke="${INK}" stroke-width="1.65" stroke-linejoin="round"/>
        <path d="M11 32C12.5 27.5 16.5 28 19 30C21.5 27 25.5 27.5 28 30C30.5 27.5 34.5 28 37 32" stroke="${INK}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="19" cy="22.5" r="1.4" fill="${INK}"/>
        <circle cx="29" cy="23.5" r="1.4" fill="${INK}"/>
        <circle cx="24" cy="19.5" r="1.2" fill="${INK}"/>
        <path d="M32 10.5C35.5 10.5 38 13 38 16.5H32V10.5Z" fill="${SKY}" stroke="${INK}" stroke-width="1.5" stroke-linejoin="round"/>
        `,
        extraClass
      );
    },

    nigiri(size = 44, extraClass = "") {
      return wrap(
        size,
        `
        <rect x="11" y="22" width="24" height="10" rx="5" fill="${SKY}" transform="translate(2, 2)"/>
        <path d="M11 26C11 21 15 17 24 17C33 17 37 21 37 26C37 28 35.5 29.5 33.5 29.5H14.5C12.5 29.5 11 28 11 26Z" fill="${LAVENDER}" stroke="${INK}" stroke-width="1.65" stroke-linejoin="round"/>
        <path d="M13 29.5V32.5C13 34.2 14.4 35.5 16 35.5H32C33.6 35.5 35 34.2 35 32.5V29.5" stroke="${INK}" stroke-width="1.65" stroke-linecap="round"/>
        <path d="M18 19.5C20.5 22 21 25 20.5 28.5" stroke="${INK}" stroke-width="1.4" stroke-linecap="round"/>
        <path d="M25 19C27.5 21.8 28 25 27.5 28.5" stroke="${INK}" stroke-width="1.4" stroke-linecap="round"/>
        <path d="M10 11L39 14" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M12 7.5L39 12" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        `,
        extraClass
      );
    },

    ramen(size = 44, extraClass = "") {
      return wrap(
        size,
        `
        <path d="M11 24H37C37 32 31.5 37 24 37C16.5 37 11 32 11 24Z" fill="${SKY}" transform="translate(2, 2)"/>
        <path d="M10 23H38C38 31.2 32.2 36.8 24 36.8C15.8 36.8 10 31.2 10 23Z" stroke="${INK}" stroke-width="1.65" stroke-linejoin="round"/>
        <path d="M18.5 36.8L17.5 40H30.5L29.5 36.8" stroke="${INK}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M13 23C14 19.5 17 18.5 20 20C22.5 17.5 27 18 29.5 20.5C32 19 34.5 20 35.5 23" fill="${LAVENDER}" stroke="${INK}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M18 14C18 11.5 20.5 10.5 20.5 8" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M24.5 13C24.5 10.5 27 9.5 27 7" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M31 14.5C31 12.2 33 11.2 33 9" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        `,
        extraClass
      );
    },

    cocktail(size = 44, extraClass = "") {
      return wrap(
        size,
        `
        <path d="M14 15H34L24 27L14 15Z" fill="${LAVENDER}" transform="translate(2.5, 2)"/>
        <path d="M13 14H35L24 27L13 14Z" stroke="${INK}" stroke-width="1.65" stroke-linejoin="round"/>
        <path d="M24 27V39" stroke="${INK}" stroke-width="1.65" stroke-linecap="round"/>
        <path d="M17 39H31" stroke="${INK}" stroke-width="1.65" stroke-linecap="round"/>
        <circle cx="24" cy="18.5" r="2.6" fill="${SKY}" stroke="${INK}" stroke-width="1.45"/>
        <path d="M22.5 20.5L32.5 9.5" stroke="${INK}" stroke-width="1.45" stroke-linecap="round"/>
        <path d="M12 8V11M10.5 9.5H13.5" stroke="${INK}" stroke-width="1.4" stroke-linecap="round"/>
        `,
        extraClass
      );
    },

    coffee(size = 44, extraClass = "") {
      return wrap(
        size,
        `
        <path d="M13 21H32V29C32 33.4 28.4 36.5 22.5 36.5C16.6 36.5 13 33.4 13 29V21Z" fill="${SKY}" transform="translate(2, 1.5)"/>
        <path d="M12 20H32V28.5C32 33 28 36 22 36C16 36 12 33 12 28.5V20Z" stroke="${INK}" stroke-width="1.65" stroke-linejoin="round"/>
        <path d="M32 22.5H35C36.9 22.5 38.2 23.9 38.2 25.8C38.2 27.6 36.9 29 35 29H32" stroke="${INK}" stroke-width="1.6" stroke-linecap="round"/>
        <path d="M9 39H35" stroke="${INK}" stroke-width="1.65" stroke-linecap="round"/>
        <path d="M18 15C18 12.5 20.2 11.5 20.2 9" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M25.5 15C25.5 12.5 27.7 11.5 27.7 9" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        `,
        extraClass
      );
    },

    croissant(size = 44, extraClass = "") {
      return wrap(
        size,
        `
        <path d="M9 29C9 21 15.5 15.5 24 15.5C32.5 15.5 39 21 39 29C39 32.2 35.5 33.5 32.5 32C30 30.8 27 29.5 24 29.5C21 29.5 18 30.8 15.5 32C12.5 33.5 9 32.2 9 29Z" fill="${LAVENDER}" transform="translate(1.5, 2)"/>
        <path d="M8.5 28.5C8.5 20.8 15.2 15 24 15C32.8 15 39.5 20.8 39.5 28.5C39.5 31.8 36 33 33 31.5C30.4 30.2 27.3 29 24 29C20.7 29 17.6 30.2 15 31.5C12 33 8.5 31.8 8.5 28.5Z" stroke="${INK}" stroke-width="1.65" stroke-linejoin="round"/>
        <path d="M18.5 16L16.5 30.5" stroke="${INK}" stroke-width="1.45" stroke-linecap="round"/>
        <path d="M29.5 16L31.5 30.5" stroke="${INK}" stroke-width="1.45" stroke-linecap="round"/>
        <path d="M24 15V29" stroke="${INK}" stroke-width="1.45" stroke-linecap="round"/>
        <circle cx="35.5" cy="11.5" r="2" fill="${SKY}"/>
        `,
        extraClass
      );
    },

    pasta(size = 44, extraClass = "") {
      return wrap(
        size,
        `
        <path d="M10 26H38C38 33 32 37.5 24 37.5C16 37.5 10 33 10 26Z" fill="${LAVENDER}" transform="translate(2, 2)"/>
        <path d="M9.5 25.5H38.5C38.5 32.5 32.3 37.5 24 37.5C15.7 37.5 9.5 32.5 9.5 25.5Z" stroke="${INK}" stroke-width="1.65" stroke-linejoin="round"/>
        <ellipse cx="24" cy="22.5" rx="9" ry="4.5" fill="${SKY}" stroke="${INK}" stroke-width="1.5"/>
        <path d="M18 22.5C20 20.5 28 20.5 30 22.5" stroke="${INK}" stroke-width="1.4" stroke-linecap="round"/>
        <path d="M27 10V21" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M24.5 10V16.5C24.5 17.8 25.6 18.5 27 18.5C28.4 18.5 29.5 17.8 29.5 16.5V10" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        `,
        extraClass
      );
    },

    candle(size = 22, extraClass = "") {
      return wrap(
        size,
        `
        <path d="M24 9C26.5 12 27.5 14.5 26.5 16.5C25.8 18 22.2 18 21.5 16.5C20.5 14.5 21.5 12 24 9Z" fill="${SKY}" stroke="${INK}" stroke-width="1.5" stroke-linejoin="round"/>
        <rect x="19" y="20" width="10" height="17" rx="2" fill="${LAVENDER}" stroke="${INK}" stroke-width="1.6"/>
        <path d="M15 37H33" stroke="${INK}" stroke-width="1.6" stroke-linecap="round"/>
        `,
        extraClass
      );
    },

    emptyPlate(size = 56, extraClass = "") {
      return wrap(
        size,
        `
        <circle cx="25.5" cy="25.5" r="13.5" fill="${LAVENDER}" />
        <circle cx="24" cy="24" r="13" fill="#FFFFFF" stroke="${INK}" stroke-width="1.6"/>
        <circle cx="24" cy="24" r="8" fill="${SKY}" fill-opacity="0.65" stroke="${INK}" stroke-width="1.35" stroke-dasharray="2.5 2.5"/>
        <path d="M7 14V34" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M4.8 14V20C4.8 21.2 5.8 22 7 22C8.2 22 9.2 21.2 9.2 20V14" stroke="${INK}" stroke-width="1.4" stroke-linecap="round"/>
        <path d="M41 14V34" stroke="${INK}" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M41 14C43 14 43.5 17 43.5 22H41" stroke="${INK}" stroke-width="1.4" stroke-linejoin="round"/>
        `,
        extraClass
      );
    },

    forCategories(categoriesStr, size = 42) {
      const c = String(categoriesStr || "").toLowerCase();
      if (/(taco|mexican|tex-mex|latin|empanada|burrito)/.test(c)) return this.taco(size);
      if (/(sushi|japanese|omakase|izakaya|sashimi)/.test(c)) return this.nigiri(size);
      if (/(coffee|tea|cafe|espresso)/.test(c)) return this.coffee(size);
      if (/(italian|pasta|pizza|trattoria|mediterranean)/.test(c)) return this.pasta(size);
      if (/(cocktail|speakeasy|lounge|wine|pub|nightlife|bars)/.test(c)) return this.cocktail(size);
      if (/(brunch|breakfast|bakery|patisserie|pastry|french|crepe)/.test(c)) return this.croissant(size);
      return this.ramen(size);
    },
  };

  window.FoodArt = FoodArt;
})();

